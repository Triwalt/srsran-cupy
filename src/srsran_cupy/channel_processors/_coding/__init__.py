"""在 common.backend 选定的 NumPy/CuPy 数组上完成 NR SCH 编解码。

公共 TX/RX 委托 6 号 LDPC（release_25_10）与 7 号 CRC；不兼容的固定观测、
RV 等输入明确保留私有路径。元数据计算及私有核以 release_24_10 为基准。
_coding_tables.json 中的静态基图来源与版权见 NOTICE.md。
运行时不依赖参考输出、上游源码或 py3gpp。
"""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
from ...common.backend import xp as cp, GPU, to_host

from ...channel_coding import crc_bits as _public_crc_bits, crc_check as _public_crc_check
from . import _public_ldpc

if GPU:
    from ._coding_kernels import kernel
else:
    from ._numpy_kernels import kernel


def _device_id():
    return cp.cuda.Device().id if GPU else -1

_ZSETS = ((2,4,8,16,32,64,128,256),(3,6,12,24,48,96,192,384),
          (5,10,20,40,80,160,320),(7,14,28,56,112,224),
          (9,18,36,72,144,288),(11,22,44,88,176,352),
          (13,26,52,104,208),(15,30,60,120,240))
_ZS = sorted(z for group in _ZSETS for z in group)
_CRC = {'16':(16,0x1021),'24A':(24,0x864CFB),'24B':(24,0x800063)}


def _array(x, dtype, length=None):
    if not isinstance(x, cp.ndarray):
        raise TypeError(f'payload must be {cp.__name__}.ndarray')
    if x.dtype != dtype or x.ndim != 1 or not x.flags.c_contiguous:
        raise ValueError(f'expected contiguous {dtype} one-dimensional array')
    if length is not None and x.size != length:
        raise ValueError(f'length {x.size} differs from required {length}')


def _bits(x):
    _array(x, cp.uint8)
    if bool(cp.any(x > 1).item()):
        raise ValueError('unpacked bits must be 0/1')


def crc_bits(bits, kind='16'):
    """返回所选后端的 uint8 CRC 比特，不含原载荷；寄存器初值为零。"""
    _bits(bits)
    return _public_crc_bits(bits, 'CRC'+kind, xp=cp)


def append_crc(bits, kind='16'):
    return cp.concatenate((bits, crc_bits(bits,kind)))


def check_crc(bits, kind='16'):
    return bool(cp.all(crc_bits(bits,kind)==0).item())


def _qm(modulation):
    try:
        return {'QPSK':2,'16QAM':4,'64QAM':6,'256QAM':8}[modulation]
    except KeyError:
        raise NotImplementedError('unsupported coding modulation') from None


def transport_metadata(cfg, G):
    """在主机端计算编码元数据；cfg 需提供与 SchConfig 相同的相关属性。"""
    for key in ('tbs_bits','base_graph','rv','nof_layers','tbs_lbrm_bytes'):
        if type(getattr(cfg,key)) is not int:
            raise TypeError(f'{key} must be an integer')
    if type(cfg.new_data) is not bool: raise TypeError('new_data must be bool')
    if not cfg.new_data:
        raise NotImplementedError('cross-call HARQ soft combining is not implemented')
    a,bg,rv=cfg.tbs_bits,cfg.base_graph,cfg.rv
    if a<8 or a%8 or a+24>1277992 or bg not in (1,2) or rv not in range(4):
        raise ValueError('invalid TBS/base graph/RV')
    if not 1<=cfg.nof_layers<=4 or cfg.tbs_lbrm_bytes<0:
        raise ValueError('invalid layer count or LBRM size')
    q=_qm(cfg.modulation); group=q*cfg.nof_layers
    if type(G) is not int or G<=0 or G%group:
        raise ValueError('G must be positive and divisible by Qm*layers')
    ltb=16 if a<=3824 else 24; b=a+ltb
    kcb=8448 if bg==1 else 3840
    c=1 if b<=kcb else (b+kcb-25)//(kcb-24)
    lcb=24 if c>1 else 0; bp=b+c*lcb
    kb=22 if bg==1 else (10 if b>640 else 9 if b>560 else 8 if b>192 else 6)
    z=next(z for z in _ZS if z*c*kb>=bp)
    k=(22 if bg==1 else 10)*z; n=(66 if bg==1 else 50)*z
    kp=(bp+c-1)//c; cbinfo=kp-lcb; pad=kp*c-bp
    nref=min(cfg.tbs_lbrm_bytes*8*3//(2*c),25344) if cfg.tbs_lbrm_bytes else 0
    ncb=min(n,nref) if nref else n
    k0=((0,17,33,56) if bg==1 else (0,13,25,43))[rv]*ncb//n*z
    short=c-(G//group)%c
    blocks=[]; offset=0
    for r in range(c):
        e=group*((G//group)//c+(r>=short))
        if e==0: raise ValueError('G gives an empty codeblock')
        blocks.append(dict(index=r,E=e,cw_offset=offset,K=k,N=n,Zc=z,F=k-kp,
                           Kprime=kp,info_bits=cbinfo,Nref=nref,Ncb=ncb,k0=k0))
        offset+=e
    if ncb<=0 or min(ncb,k-2*z)-min(ncb,kp-2*z)>=ncb:
        raise ValueError('LBRM buffer contains no selectable bits')
    return dict(A=a,B=b,C=c,Bprime=bp,Zc=z,K=k,N=n,F=k-kp,Kprime=kp,
                cb_info_bits=cbinfo,zero_pad=pad,tb_crc_bits=ltb,cb_crc_bits=lcb,
                base_graph=bg,rv=rv,Qm=q,nof_layers=cfg.nof_layers,G=G,
                Nref=nref,Ncb=ncb,k0=k0,codeblocks=blocks)


@lru_cache(maxsize=102)
def _basegraph(bg,z,device):
    ils=next(i for i,g in enumerate(_ZSETS) if z in g)
    tables=json.loads(Path(__file__).with_name('_coding_tables.json').read_text())
    m,n=(46,68) if bg==1 else (42,52)
    return cp.asarray(tables[str(bg)][ils],dtype=cp.int32).reshape(m,n)


@lru_cache(maxsize=102)
def _sparse_basegraph(bg,z,device):
    """按行保存基图的有效边；主机端只处理静态表，不读取载荷或设备数组。"""
    ils=next(i for i,g in enumerate(_ZSETS) if z in g)
    tables=json.loads(Path(__file__).with_name('_coding_tables.json').read_text())
    m,n=(46,68) if bg==1 else (42,52)
    dense=tables[str(bg)][ils]
    rows=[0]; cols=[]; shifts=[]
    for r in range(m):
        for j in range(n):
            s=dense[r*n+j]
            if s>=0:
                cols.append(j); shifts.append(s)
        rows.append(len(cols))
    result=(cp.asarray(rows,dtype=cp.int32), cp.asarray(cols,dtype=cp.int32),
            cp.asarray(shifts,dtype=cp.int32), len(cols))
    # 首次 H2D 完成后才返回缓存表，避免另一条 nonblocking CUDA stream 读到未完成的数据。
    # 表一经建立便不再修改，后续命中缓存时无需重复同步。
    if GPU:
        cp.cuda.get_current_stream().synchronize()
    return result


def ldpc_encode(cb_bits, base_graph, Zc):
    """编码 K 个系统比特，打孔前 2Z 个比特后返回 N 个比特。"""
    if base_graph not in (1,2) or Zc not in _ZS: raise ValueError('invalid BG/Zc')
    m,n=(46,68) if base_graph==1 else (42,52)
    _bits(cb_bits); _array(cb_bits,cp.uint8,(n-m)*Zc)
    h=_basegraph(base_graph,Zc,_device_id())
    full=cp.zeros(n*Zc,dtype=cp.uint8); tmp=cp.empty(Zc,dtype=cp.uint8)
    kernel('encode')((1,),(((Zc+31)//32)*32,), (cb_bits,h,full,tmp,Zc,m,n))
    return full[2*Zc:].copy()


def _selection_cycle(meta):
    z,k,kp,ncb,k0=(meta[x] for x in ('Zc','K','Kprime','Ncb','k0'))
    idx=(cp.arange(ncb,dtype=cp.int32)+k0)%ncb
    # codeword 已去掉前 2Z 个打孔位，filler 区间也需换算到同一坐标后跳过。
    idx=idx[(idx<kp-2*z)|(idx>=k-2*z)]
    if not idx.size: raise ValueError('no selectable bits')
    return idx


def _selection(meta):
    idx=_selection_cycle(meta)
    return idx[cp.arange(meta['E'],dtype=cp.int32)%idx.size]


def rate_match(codeword, meta, Qm):
    _bits(codeword); _array(codeword,cp.uint8,meta['N'])
    return codeword[_selection(meta)].reshape(Qm,-1).T.ravel()


def rate_recover(llr, meta, Qm):
    """撤销比特交织并合并重复观测，返回含打孔位的 float32 LLR。

    普通 LLR 限于 +/-120，+/-127 专门表示固定比特约束；不能将其当作普通饱和值。
    打孔位保留为 0，filler 位设为 +127，表示已知为零。
    """
    _array(llr,cp.int8,meta['E'])
    valid=(cp.abs(llr.astype(cp.int16))<=120)|(cp.abs(llr.astype(cp.int16))==127)
    if not bool(cp.all(valid).item()): raise ValueError('LLR must be finite +/-120 or fixed +/-127')
    out=cp.zeros(meta['N']+2*meta['Zc'],dtype=cp.float32)
    idx=_selection_cycle(meta)
    x=llr.reshape(-1,Qm).T.ravel()
    kernel('recover')(((idx.size+255)//256,),(256,),
                     (x,idx,out,idx.size,x.size,meta['Zc']))
    # filler 是已知零比特，用固定 +127 约束表示，不能与打孔位的未知 LLR=0 混淆。
    out[meta['Kprime']:meta['K']]=127
    return out


def ldpc_decode(full_llr, base_graph, Zc, Kprime, *, max_iterations=20, early_stop=True):
    """对一个 CB 做 layered normalized min-sum 译码，并返回迭代次数和 syndrome 统计。"""
    if base_graph not in (1,2) or Zc not in _ZS: raise ValueError('invalid BG/Zc')
    if type(max_iterations) is not int or max_iterations<1 or type(early_stop) is not bool:
        raise ValueError('invalid decoder iteration options')
    m,n=(46,68) if base_graph==1 else (42,52)
    if type(Kprime) is not int or not 0<Kprime<=(n-m)*Zc: raise ValueError('invalid Kprime')
    _array(full_llr,cp.float32,n*Zc)
    if not bool(cp.all(cp.isfinite(full_llr)).item()): raise ValueError('nonfinite LLR')
    out,info=_decode_batch(full_llr,base_graph,Zc,Kprime,1,max_iterations,early_stop)
    it,bad=map(int,to_host(info))
    return out[0],dict(iterations=it,syndrome_weight=bad,parity_ok=bad==0,
                    algorithm='layered normalized min-sum',normalization=0.75)


def _decode_batch(full_llr,bg,z,kp,count,maxiter,early):
    m,n=(46,68) if bg==1 else (42,52)
    rows,cols,shifts,edges=_sparse_basegraph(bg,z,_device_id())
    # L 用 float64 累加后验 LLR，且不裁剪，以保留 L-R 的外信息。
    # 校验消息 R 用 float32 存储并限于 1e6，逐行更新顺序与 decode 相同。
    # fixed 用 int8 单独记录固定约束的符号，迭代消息不能改变它。
    L=cp.empty(count*n*z,dtype=cp.float64)
    fixed=cp.empty(count*n*z,dtype=cp.int8)
    kernel('prepare_decode')(((L.size+255)//256,),(256,),
        (full_llr,L,fixed,L.size,n*z,(n-m)*z,kp))
    R=cp.zeros(count*edges*z,dtype=cp.float32)
    out=cp.empty((count,(n-m)*z),dtype=cp.uint8)
    info=cp.empty(count*2,dtype=cp.int32)
    kernel('decode_sparse')((count,),(((z+31)//32)*32,),
        (L,fixed,R,rows,cols,shifts,out,info,z,m,n,edges,maxiter,int(early),cp.float32(0.75)))
    return out,info


def _recover_batch(llr,meta):
    z,k,kp,ncb,k0=(meta[x] for x in ('Zc','K','Kprime','Ncb','k0'))
    lo=min(ncb,max(0,kp-2*z)); hi=min(ncb,max(0,k-2*z))
    gap=hi-lo; unique=ncb-gap
    first=k0-min(max(k0-lo,0),gap)
    count=meta['C']; nz=meta['N']+2*z
    out=cp.zeros((count,nz),dtype=cp.float32)
    group=meta['Qm']*meta['nof_layers']
    ebase=group*((meta['G']//group)//count)
    short=count-(meta['G']//group)%count
    kernel('recover_batch')(((unique+255)//256,count),(256,),
        (llr,out,unique,first,lo,gap,z,nz,meta['Qm'],ebase,group,short))
    kernel('fill_recovered')(((out.size+255)//256,),(256,),
        (out,out.size,nz,kp,k))
    return out


def _device_diagnostics():
    if not GPU:
        return dict(payload_backend='numpy CPU',gpu_device=None,gpu_name=None,
                    host_payload_fallback=False,harq_soft_combining=False,
                    scheduling='decode: NumPy recovery and layered CB decoding; encode: host CB loop')
    device=cp.cuda.Device().id
    name=cp.cuda.runtime.getDeviceProperties(device)['name']
    if isinstance(name,bytes): name=name.decode()
    return dict(payload_backend='cupy CUDA',gpu_device=device,gpu_name=name,
                host_payload_fallback=False,harq_soft_combining=False,
                scheduling='decode: batched GPU recovery, sparse-edge CB CTAs, independent early stop, batched CRC; encode: host CB loop')


def encode_transport_block(tb_bytes, cfg, G):
    """将打包的 uint8 TB 编码为速率匹配比特，同时保留各阶段 GPU 数组和编码元数据。"""
    meta=transport_metadata(cfg,G)
    _array(tb_bytes,cp.uint8,meta['A']//8)
    bits=cp.unpackbits(tb_bytes,bitorder='big')
    restriction=_public_ldpc.tx_restriction(meta)
    if restriction is None:
        output,stages=_public_ldpc.encode(bits,meta)
        stages.update(tb_bytes=tb_bytes.copy(),tb_bits=bits,rate_matched_bits=output)
        return output,stages,{**_device_diagnostics(),**meta,
            'ldpc_segmenter_path':'channel_coding.ldpc.segment_tx',
            'ldpc_encode_path':'channel_coding.ldpc.encode',
            'ldpc_rate_match_path':'channel_coding.ldpc.rate_match',
            'ldpc_public_restriction':None,'crc_path':'channel_coding.crc',
            'scheduling':'public LDPC segmentation, per-CB encoding and rate matching'}
    withcrc=append_crc(bits,'16' if meta['tb_crc_bits']==16 else '24A')
    padded=cp.pad(withcrc,(0,meta['zero_pad']))
    stages={'tb_bytes':tb_bytes.copy(),'tb_bits':bits,'tb_with_crc':withcrc,
            'tb_crc_bits':withcrc[-meta['tb_crc_bits']:]}
    outputs=[]
    for cb in meta['codeblocks']:
        r=cb['index']; start=r*meta['cb_info_bits']
        info=padded[start:start+meta['cb_info_bits']]
        data=append_crc(info,'24B') if meta['C']>1 else info
        if meta['C']>1: stages[f'cb_{r}_crc_bits']=data[-24:]
        data=cp.pad(data,(0,meta['F']))
        cw=ldpc_encode(data,meta['base_graph'],meta['Zc'])
        rm=rate_match(cw,cb,meta['Qm'])
        stages.update({f'cb_{r}_bits':data,f'cb_{r}_encoded':cw,f'cb_{r}_rate_matched':rm})
        outputs.append(rm)
    output=cp.concatenate(outputs); stages['rate_matched_bits']=output
    return output,stages,{**_device_diagnostics(),**meta,
        'ldpc_segmenter_path':'channel_processors._coding private segmentation',
        'ldpc_encode_path':'channel_processors._coding.ldpc_encode',
        'ldpc_rate_match_path':'channel_processors._coding.rate_match',
        'ldpc_public_restriction':restriction,'crc_path':'channel_coding.crc'}


def decode_transport_block(descrambled_llr_int8, cfg, G, *, options=None):
    """从解扰后的 int8 LLR 恢复 TB，并核对 CB/TB CRC 与固定比特约束。

    不做跨调用 HARQ 软合并。全零 LLR 即使 CRC 余数为零，也不视为成功接收。
    """
    meta=transport_metadata(cfg,G)
    _array(descrambled_llr_int8,cp.int8,G)
    maxiter=20 if options is None else options.max_iterations
    early=True if options is None else options.early_stop
    if type(maxiter) is not int or maxiter<1 or type(early) is not bool:
        raise ValueError('invalid decoder options')
    stages={'descrambled_llr':descrambled_llr_int8.copy()}; pieces=[]; cbd=[]
    stats=cp.zeros(3,dtype=cp.int32)
    kernel('llr_stats')((min(128,(G+255)//256),),(256,),(descrambled_llr_int8,stats,G))
    nonzero,nfixed,invalid=map(int,to_host(stats))
    if invalid: raise ValueError('LLR must be finite +/-120 or fixed +/-127')
    restriction=_public_ldpc.decode_restriction(meta,nonzero,nfixed)
    public_decode=restriction is None
    recovery_restriction=(restriction if not public_decode else
        _public_ldpc.recovery_restriction(descrambled_llr_int8,meta))
    public_recovery=recovery_restriction is None
    recovered_batch=(_public_ldpc.recover(descrambled_llr_int8,meta) if public_recovery else
        _recover_batch(descrambled_llr_int8,meta))
    if public_decode:
        decoded_batch,public_results=_public_ldpc.decode(recovered_batch,meta,maxiter,early)
        decode_info=None
    else:
        decoded_batch,decode_info=_decode_batch(recovered_batch,meta['base_graph'],meta['Zc'],
            meta['Kprime'],meta['C'],maxiter,early)
    crc_status=cp.empty(meta['C']+1,dtype=cp.int32)
    if meta['C']>1:
        crc_status[:meta['C']]=_public_crc_check(
            decoded_batch[:,:meta['Kprime']],'CRC24B',xp=cp)
    else:
        crc_status[0]=1
    for cb in meta['codeblocks']:
        r=cb['index']; recovered=recovered_batch[r]; decoded=decoded_batch[r]
        data=decoded[:meta['Kprime']]
        if meta['C']>1: stages[f'cb_{r}_crc_bits']=data[-24:]
        pieces.append(data[:meta['cb_info_bits']])
        stages.update({f'cb_{r}_recovered_llr':recovered,f'cb_{r}_decoded':decoded})
    withcrc=cp.concatenate(pieces)[:meta['B']]
    crc_status[meta['C']]=_public_crc_check(
        withcrc,'CRC16' if meta['tb_crc_bits']==16 else 'CRC24A',xp=cp)
    status=to_host(crc_status)
    private_info=None if public_decode else to_host(decode_info)
    decoder_path=('channel_coding.ldpc.decode' if public_decode else
                  'channel_processors._coding._decode_batch')
    recovery_path=('channel_coding.ldpc.segment_rx + channel_coding.ldpc.rate_dematch'
        if public_recovery else 'channel_processors._coding._recover_batch')
    for cb in meta['codeblocks']:
        r=cb['index']
        if public_decode:
            result=public_results[r]; it=result.iterations
            parity_ok=result.converged; bad=0 if parity_ok else None
        else:
            it,bad=map(int,private_info[r*2:r*2+2]); parity_ok=bad==0
        cbd.append({**cb,'iterations':it,'syndrome_weight':bad,'parity_ok':parity_ok,
            'algorithm':('public integer min-sum' if public_decode else
                         'layered normalized min-sum'),
            'normalization':0.8 if public_decode else 0.75,
            'decoder_path':decoder_path,'rate_recovery_path':recovery_path,
            'decoder_backend':'cupy CUDA' if GPU else 'numpy CPU',
            'public_decoder_restriction':restriction,
            'public_recovery_restriction':recovery_restriction,
            'syndrome_weight_available':not public_decode or parity_ok,
            'cb_crc_ok':bool(status[r]) if meta['C']>1 else None})
    crcok=bool(status[-1])
    tb=cp.packbits(withcrc[:meta['A']],bitorder='big')
    fixed_input=cp.abs(descrambled_llr_int8.astype(cp.int16))==127
    fixed_violations=0
    if nfixed:
        # 按原始观测重新编码核对固定约束：相反的重复固定 LLR 可能已在速率恢复时抵消为擦除，
        # 仅检查合并后的 LLR 会漏掉这种矛盾。
        reencoded,_,_=encode_transport_block(tb,cfg,G)
        fixed_violations=int(cp.count_nonzero(
            fixed_input & (reencoded!=(descrambled_llr_int8<0))))
    ok=bool(crcok and all(x['cb_crc_ok'] is not False for x in cbd)
            and nonzero>0 and fixed_violations==0)
    stages.update(tb_with_crc=withcrc,tb_bits=withcrc[:meta['A']],tb_bytes=tb,
                  tb_crc_bits=withcrc[-meta['tb_crc_bits']:])
    diag={**_device_diagnostics(),**meta,'codeblocks':cbd,'tb_crc_remainder_zero':crcok,
          'tb_crc_ok':ok,'llr_nonzero_count':nonzero,'llr_has_information':nonzero>0,
          'fixed_constraint_violations':fixed_violations,
          'fixed_constraints_ok':fixed_violations==0,
          'max_iterations':maxiter,'early_stop':early,
          'ldpc_decode_path':decoder_path,'ldpc_rate_dematch_path':recovery_path,
          'ldpc_public_restriction':restriction,
          'ldpc_public_recovery_restriction':recovery_restriction,
          'crc_path':'channel_coding.crc',
          'public_ldpc_cache':('module 6 retains per-metadata HARQ copies; new_data=True; '
              'no combining; GPU implementation is bound to its initialization device'),
          'scheduling':('per-CB public integer decoder with independent early stopping'
              if public_decode else _device_diagnostics()['scheduling']),
          'rate_recovery':'reference ordered saturated sum +/-120; fixed +/-127; puncture=0; filler=+127',
          'failure_reason':None if ok else ('no informative LLR' if not nonzero else
              'fixed LLR constraint violated' if fixed_violations else 'CRC failed')}
    return tb,ok,stages,diag
