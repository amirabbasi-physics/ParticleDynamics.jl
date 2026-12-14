# Small bridge to the driver bindings already supplied by CUDA.jl. This code
# does not create graphs or query the driver when the module is loaded.
const ConditionalCUDA = CUDA.CUDACore

function _device_set_rebuild_condition_kernel!(handle::UInt64,state)
    value = UInt32(_device_rebuild_requested(state))
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),handle,value)
    return
end

"""
    capture_graph(f) -> CuGraph

`CUDA.capture(f)` on a fresh stream. CUDA.jl frees an array on the stream that
last used it, from a finalizer that may run on any thread. If that stream is the
one being captured, the free lands in the capture: it fails ("does not refer to
an active allocation" or "not permitted when stream is capturing"), and a child
graph that holds a memory node cannot be embedded (`cuGraphAddChildGraphNode` →
CUDA_ERROR_NOT_SUPPORTED, "Child graph ownership must be moved…"). Seen 12 Oct with
16 Julia threads. Neither disabling finalizers on the capturing thread nor pausing
GC (`CUDA.capture` already does) prevents it: finalizers queued earlier still run
on other threads. A stream created here owns no memory, so no finalizer can target
it during the capture. Relaxed mode: launching on this stream moves the ownership
of arrays last used on the task stream, which synchronizes that (non-capturing)
stream, an API call that global mode forbids during any capture. The graph is
launched later on the task stream, as before.

The stream is non-blocking. A finalizer that frees an array owned by the legacy
default stream (`cuMemFreeAsync` on CU_STREAM_LEGACY) while a *blocking* stream is
capturing fails with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT and invalidates the capture
(seen 14 Oct, about once per full test suite). A non-blocking stream has no
implicit synchronization with the legacy stream. As a backstop, an invalidated
capture (which executes no GPU work) is repeated on a fresh stream, up to
`attempts` times.
"""
# `high=true`: capture on the highest-priority stream; its kernel nodes keep that priority in
# graphs instantiated with CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY (`GRAPH_FLAGS`).
const _CAPTURE_USES_MODE = :mode in Base.kwarg_decl(first(methods(CUDA.capture)))
const _CAPTURE_USES_STREAM = :stream in Base.kwarg_decl(first(methods(CUDA.capture)))
const _HAS_CUDA_CAPTURE_INTO = isdefined(CUDA, :capture!)
const _HAS_RAW_CAPTURE_INTO =
    !isdefined(ConditionalCUDA, :begin_capture) &&
    isdefined(ConditionalCUDA, :cuStreamBeginCaptureToGraph) &&
    isdefined(ConditionalCUDA, :cuStreamGetCaptureInfo_v3) &&
    isdefined(ConditionalCUDA, :cuStreamEndCapture)
const _HAS_CAPTURE_INTO = _HAS_CUDA_CAPTURE_INTO || _HAS_RAW_CAPTURE_INTO

function capture_graph(f;attempts::Int=4,high::Bool=false)
    for _ in 1:attempts
        s=high ? CUDA.CuStream(;flags=ConditionalCUDA.STREAM_NON_BLOCKING,priority=last(CUDA.priority_range())) :
                 CUDA.CuStream(;flags=ConditionalCUDA.STREAM_NON_BLOCKING)
        g=if _CAPTURE_USES_STREAM && _CAPTURE_USES_MODE
            CUDA.capture(f;stream=s,mode=ConditionalCUDA.STREAM_CAPTURE_MODE_RELAXED,throw_error=false)
        else
            CUDA.stream!(s) do
                if _CAPTURE_USES_MODE
                    CUDA.capture(f;mode=ConditionalCUDA.STREAM_CAPTURE_MODE_RELAXED,throw_error=false)
                else
                    CUDA.capture(f;flags=ConditionalCUDA.STREAM_CAPTURE_MODE_RELAXED,throw_error=false)
                end
            end
        end
        g===nothing || return g
        CUDA.synchronize()
    end
    error("CUDA graph capture was invalidated $attempts times in a row.")
end

function _dedup_nodes(deps::AbstractVector{ConditionalCUDA.CUgraphNode})
    n=length(deps)
    n<=1 && return ConditionalCUDA.CUgraphNode[deps...]
    out=ConditionalCUDA.CUgraphNode[]
    sizehint!(out,n)
    for h in deps
        h in out || push!(out,h)
    end
    return out
end

function _merge_nodes(vecs...)
    out=ConditionalCUDA.CUgraphNode[]
    for v in vecs
        v===nothing && continue
        if v isa ConditionalCUDA.CUgraphNode
            v in out || push!(out,v)
        else
            for h in v
                h in out || push!(out,h)
            end
        end
    end
    return out
end

# Reusable pair of fresh non-blocking capture streams (normal & lazy high-priority) for
# flat graph construction via `CUDA.capture!` (`cuStreamBeginCaptureToGraph`).
mutable struct _GraphCaptureStreams
    norm::CUDA.CuStream
    high::Union{Nothing,CUDA.CuStream}
end
_GraphCaptureStreams()=_GraphCaptureStreams(
    CUDA.CuStream(;flags=ConditionalCUDA.STREAM_NON_BLOCKING),nothing)

function _capture_stream(st::_GraphCaptureStreams,high::Bool)
    high || return st.norm
    if st.high===nothing
        st.high=CUDA.CuStream(;flags=ConditionalCUDA.STREAM_NON_BLOCKING,
                              priority=last(CUDA.priority_range()))
    end
    return st.high::CUDA.CuStream
end

"""Capture `f` directly as flat kernel/memset nodes into `graph` after `deps`, avoiding
nested `cuGraphAddChildGraphNode` wrappers on CUDA 12.3+ drivers while preserving exact
per-stream node priority. Uses `CUDA.capture!` when provided by CUDA.jl (respecting its
capture lifecycle and memory leasing), falls back to direct `cuStreamBeginCaptureToGraph`
on older CUDA.jl builds without `begin_capture`, and to `_add_child_graph!` on older drivers."""
function _capture_into!(graph::CUDA.CuGraph,f,
                        deps::AbstractVector{ConditionalCUDA.CUgraphNode};
                        high::Bool=false,streams::Union{Nothing,_GraphCaptureStreams}=nothing)
    CC=ConditionalCUDA
    deps_u=_dedup_nodes(deps)
    if _HAS_CUDA_CAPTURE_INTO && CUDA.driver_version()>=v"12.3" && (!hasproperty(graph,:owned) || graph.owned)
        s=streams!==nothing ? _capture_stream(streams,high) :
            (high ? CUDA.CuStream(;flags=CC.STREAM_NON_BLOCKING,priority=last(CUDA.priority_range())) :
                    CUDA.CuStream(;flags=CC.STREAM_NON_BLOCKING))
        after=CUDA.CuGraphNode[CUDA.CuGraphNode(h,graph) for h in deps_u]
        frontier=CUDA.capture!(f,graph;after=after,stream=s,mode=CC.STREAM_CAPTURE_MODE_RELAXED)
        isempty(frontier) && return deps_u
        return CC.CUgraphNode[n.handle for n in frontier]
    elseif _HAS_RAW_CAPTURE_INTO && CUDA.driver_version()>=v"12.3"
        s=streams!==nothing ? _capture_stream(streams,high) :
            (high ? CUDA.CuStream(;flags=CC.STREAM_NON_BLOCKING,priority=last(CUDA.priority_range())) :
                    CUDA.CuStream(;flags=CC.STREAM_NON_BLOCKING))
        old_gc=GC.enable(false)
        try
            ndeps=Csize_t(length(deps_u))
            GC.@preserve graph deps_u begin
                dptr=ndeps==0 ? Ptr{CC.CUgraphNode}(C_NULL) : pointer(deps_u)
                CC.cuStreamBeginCaptureToGraph(s,graph.handle,dptr,C_NULL,ndeps,CC.STREAM_CAPTURE_MODE_RELAXED)
            end
            out=CC.CUgraphNode[]
            try
                CUDA.stream!(f,s)
                st=Ref{CC.CUstreamCaptureStatus}()
                id=Ref{CC.cuuint64_t}()
                gout=Ref{CC.CUgraph}()
                deps_out=Ref{Ptr{CC.CUgraphNode}}()
                n_out=Ref{Csize_t}(0)
                CC.cuStreamGetCaptureInfo_v3(s,st,id,gout,deps_out,C_NULL,n_out)
                if st[]==CC.CU_STREAM_CAPTURE_STATUS_ACTIVE && n_out[]>0 && deps_out[]!=C_NULL
                    n=Int(n_out[])
                    resize!(out,n)
                    @inbounds for i in 1:n
                        out[i]=unsafe_load(deps_out[],i)
                    end
                end
                g_end=Ref{CC.CUgraph}()
                CC.cuStreamEndCapture(s,g_end)
            catch
                try
                    g_end=Ref{CC.CUgraph}()
                    CC.cuStreamEndCapture(s,g_end)
                catch
                end
                rethrow()
            end
            return isempty(out) ? deps_u : out
        finally
            GC.enable(old_gc)
        end
    end
    n=_add_child_graph!(graph,capture_graph(f;high),deps_u)
    return CC.CUgraphNode[n]
end
_capture_into!(f::Function,graph::CUDA.CuGraph,
               deps::AbstractVector{ConditionalCUDA.CUgraphNode};
               high::Bool=false,streams::Union{Nothing,_GraphCaptureStreams}=nothing)=
    _capture_into!(graph,f,deps;high,streams)

function _add_child_graph!(parent,child,dependencies)
    deps_u=_dedup_nodes(dependencies)
    node=Ref{ConditionalCUDA.CUgraphNode}()
    ConditionalCUDA.cuGraphAddChildGraphNode(node,parent,deps_u,length(deps_u),child)
    return node[]
end

function _add_conditional_node_raw!(parent_handle::ConditionalCUDA.CUgraph, ctx,
                                    handle, deps::AbstractVector{ConditionalCUDA.CUgraphNode})
    CC=ConditionalCUDA
    deps_u=_dedup_nodes(deps)
    params=Ref(CC.CUgraphNodeParams(ntuple(_->UInt8(0),256)))
    node=Ref{CC.CUgraphNode}()
    GC.@preserve params deps_u begin
        p=Base.unsafe_convert(Ptr{CC.CUgraphNodeParams},params)
        p.type=CC.CU_GRAPH_NODE_TYPE_CONDITIONAL
        p.conditional=CC.CUDA_CONDITIONAL_NODE_PARAMS(handle,CC.CU_GRAPH_COND_TYPE_IF,
            UInt32(1),C_NULL,Base.unsafe_convert(CC.CUcontext,ctx))
        CC.cuGraphAddNode_v2(node,parent_handle,deps_u,C_NULL,length(deps_u),params)
        # The DRIVER supplies this array. It is not caller-allocated storage,
        # and neither it nor the body graph must be independently destroyed.
        body=unsafe_load(params[].conditional.phGraph_out)
        return node[],body
    end
end

function _add_conditional_graph_deps!(parent::CUDA.CuGraph,handle,deps::AbstractVector{ConditionalCUDA.CUgraphNode})
    GC.@preserve parent begin
        return _add_conditional_node_raw!(Base.unsafe_convert(ConditionalCUDA.CUgraph,parent),parent.ctx,handle,deps)
    end
end

function _add_conditional_graph!(parent::CUDA.CuGraph,handle,dependency)
    return _add_conditional_graph_deps!(parent,handle,ConditionalCUDA.CUgraphNode[dependency])
end

"""
    device_conditional_graph(prefix, rebuild, suffix, state)

Build an experimental graph whose GPU predicate selects the rebuild body.
`prefix` must write DN_REQUEST/DN_ERROR on device; suffix consumers must guard
list validity themselves because a rebuild can fail. Callables must already
be capture-safe and warmed. This function captures but executes no GPU work.

The root owns the conditional handle/body. Child graphs are ordinary captured
graphs copied by the driver, without conditional nodes of their own. Retain
all referenced GPU arrays for the graph lifetime. Driver/compiler support is
checked by actual graph creation and instantiation, not an assumed version.
"""
function device_conditional_graph(prefix::F,rebuild::G,suffix::H,state) where {F,G,H}
    CC=ConditionalCUDA
    graph=CUDA.CuGraph()
    streams=_GraphCaptureStreams()
    handle=Ref{CC.CUgraphConditionalHandle}()
    CC.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
    # Compile and device-link the setter BEFORE capture, without executing it
    # outside its owning graph. CUDA.jl links the extern against libcudadevrt.
    CUDA.@cuda launch=false _device_set_rebuild_condition_kernel!(handle[],state)
    CUDA.synchronize()
    first=_capture_into!(graph,CC.CUgraphNode[];streams) do
        prefix()
        CUDA.@cuda threads=1 blocks=1 _device_set_rebuild_condition_kernel!(handle[],state)
    end
    conditional,body=_add_conditional_graph_deps!(graph,handle[],first)
    _add_child_graph!(body,capture_graph(rebuild),CC.CUgraphNode[])
    _capture_into!(graph,suffix,CC.CUgraphNode[conditional];streams)
    return graph
end

function _device_set_flag_condition_kernel!(handle::UInt64,flags,idx::Int32)
    value=UInt32((@inbounds flags[idx])!=zero(eltype(flags)))
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),handle,value)
    return
end

# Fused 1-launch dual conditional setter for nested maintenance graphs (`h_maint = b | p`, `h_build = b`).
function _device_set_nested_maint_condition_kernel!(h_maint::UInt64,h_build::UInt64,
                                                    bflags,bidx::Int32,pflags,pidx::Int32)
    @inbounds begin
        bv=UInt32(bflags[bidx]!=zero(eltype(bflags)))
        pv=UInt32(pflags[pidx]!=zero(eltype(pflags)))
    end
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_maint,bv|pv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_build,bv)
    return
end

# Fused 1-launch triple setter (`h_maint = b | p`, `h_build = b`, `h_prune = p`) for general
# nested conditionals when `build` does not imply `prune`.
function _device_set_nested_both_conditions_kernel!(h_maint::UInt64,h_build::UInt64,h_prune::UInt64,
                                                    bflags,bidx::Int32,pflags,pidx::Int32)
    @inbounds begin
        bv=UInt32(bflags[bidx]!=zero(eltype(bflags)))
        pv=UInt32(pflags[pidx]!=zero(eltype(pflags)))
    end
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_maint,bv|pv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_build,bv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_prune,pv)
    return
end

# Fused 1-launch setter for nested maintenance + mirrored build handle (`h_extra = b`, e.g. k-space copy).
function _device_set_nested_maint_extra_kernel!(h_maint::UInt64,h_build::UInt64,h_extra::UInt64,
                                                bflags,bidx::Int32,pflags,pidx::Int32)
    @inbounds begin
        bv=UInt32(bflags[bidx]!=zero(eltype(bflags)))
        pv=UInt32(pflags[pidx]!=zero(eltype(pflags)))
    end
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_maint,bv|pv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_build,bv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_extra,bv)
    return
end

# Fused 1-launch setter for two flat conditional handles (fallback when nested conditionals are disabled).
function _device_set_two_flag_conditions_kernel!(h1::UInt64,f1,idx1::Int32,h2::UInt64,f2,idx2::Int32)
    @inbounds begin
        v1=UInt32(f1[idx1]!=zero(eltype(f1)))
        v2=UInt32(f2[idx2]!=zero(eltype(f2)))
    end
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h1,v1)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h2,v2)
    return
end

# Fused 1-launch setter for two flat conditional handles + optional mirrored handle `h_extra = v1`.
function _device_set_two_flag_extra_kernel!(h1::UInt64,h_extra::UInt64,f1,idx1::Int32,h2::UInt64,f2,idx2::Int32)
    @inbounds begin
        v1=UInt32(f1[idx1]!=zero(eltype(f1)))
        v2=UInt32(f2[idx2]!=zero(eltype(f2)))
    end
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h1,v1)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_extra,v1)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h2,v2)
    return
end

# Fused 1-launch 4-handle setter (`h_maint = b | p`, `h_build = b`, `h_prune = p`, `h_extra = b`).
function _device_set_nested_both_extra_kernel!(h_maint::UInt64,h_build::UInt64,h_prune::UInt64,h_extra::UInt64,
                                               bflags,bidx::Int32,pflags,pidx::Int32)
    @inbounds begin
        bv=UInt32(bflags[bidx]!=zero(eltype(bflags)))
        pv=UInt32(pflags[pidx]!=zero(eltype(pflags)))
    end
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_maint,bv|pv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_build,bv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_prune,pv)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h_extra,bv)
    return
end

_nested_conditionals_supported()::Bool=CUDA.functional() && CUDA.driver_version()>=v"12.4"

# Append a single outer `h_maint = build | prune` conditional node with inner nested `cond_build`
# (and inner `cond_prune` when `!build_implies_prune`), driven by 1 fused setter launch.
# Falls back cleanly to 2 flat conditional nodes (still driven by 1 fused setter launch) when
# `!allow_nested` or on CUDA drivers older than 12.4.
function _add_nested_maint_node!(graph::CUDA.CuGraph,deps::AbstractVector{ConditionalCUDA.CUgraphNode},
                                 streams::_GraphCaptureStreams,prefix,
                                 bflags,bidx::Integer,build_body,
                                 pflags,pidx::Integer,prune_body;
                                 mid=nothing,build_implies_prune::Bool=true,
                                 extra_handle::Union{Nothing,UInt64}=nothing,
                                 allow_nested::Bool=true)
    CC=ConditionalCUDA
    bi=Int32(bidx); pi=Int32(pidx)
    if allow_nested && _nested_conditionals_supported()
        h_maint=Ref{CC.CUgraphConditionalHandle}()
        h_build=Ref{CC.CUgraphConditionalHandle}()
        CC.cuGraphConditionalHandleCreate(h_maint,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CC.cuGraphConditionalHandleCreate(h_build,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
        if build_implies_prune
            if extra_handle!==nothing
                CUDA.@cuda launch=false _device_set_nested_maint_extra_kernel!(h_maint[],h_build[],extra_handle,bflags,bi,pflags,pi)
                CUDA.synchronize()
                first=_capture_into!(graph,deps;streams) do
                    prefix===nothing || prefix()
                    CUDA.@cuda threads=1 blocks=1 _device_set_nested_maint_extra_kernel!(h_maint[],h_build[],extra_handle,bflags,bi,pflags,pi)
                end
            else
                CUDA.@cuda launch=false _device_set_nested_maint_condition_kernel!(h_maint[],h_build[],bflags,bi,pflags,pi)
                CUDA.synchronize()
                first=_capture_into!(graph,deps;streams) do
                    prefix===nothing || prefix()
                    CUDA.@cuda threads=1 blocks=1 _device_set_nested_maint_condition_kernel!(h_maint[],h_build[],bflags,bi,pflags,pi)
                end
            end
            cond_maint,maint_body=_add_conditional_graph_deps!(graph,h_maint[],first)
            cond_build,build_sub=_add_conditional_node_raw!(maint_body,graph.ctx,h_build[],CC.CUgraphNode[])
            _add_child_graph!(build_sub,capture_graph(build_body),CC.CUgraphNode[])
            pdeps=CC.CUgraphNode[cond_build]
            if mid!==nothing
                pdeps=CC.CUgraphNode[_add_child_graph!(maint_body,capture_graph(mid),pdeps)]
            end
            _add_child_graph!(maint_body,capture_graph(prune_body),pdeps)
            return first,CC.CUgraphNode[cond_maint]
        else
            h_prune=Ref{CC.CUgraphConditionalHandle}()
            CC.cuGraphConditionalHandleCreate(h_prune,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
            if extra_handle!==nothing
                CUDA.@cuda launch=false _device_set_nested_both_extra_kernel!(h_maint[],h_build[],h_prune[],extra_handle,bflags,bi,pflags,pi)
                CUDA.synchronize()
                first=_capture_into!(graph,deps;streams) do
                    prefix===nothing || prefix()
                    CUDA.@cuda threads=1 blocks=1 _device_set_nested_both_extra_kernel!(h_maint[],h_build[],h_prune[],extra_handle,bflags,bi,pflags,pi)
                end
            else
                CUDA.@cuda launch=false _device_set_nested_both_conditions_kernel!(h_maint[],h_build[],h_prune[],bflags,bi,pflags,pi)
                CUDA.synchronize()
                first=_capture_into!(graph,deps;streams) do
                    prefix===nothing || prefix()
                    CUDA.@cuda threads=1 blocks=1 _device_set_nested_both_conditions_kernel!(h_maint[],h_build[],h_prune[],bflags,bi,pflags,pi)
                end
            end
            cond_maint,maint_body=_add_conditional_graph_deps!(graph,h_maint[],first)
            cond_build,build_sub=_add_conditional_node_raw!(maint_body,graph.ctx,h_build[],CC.CUgraphNode[])
            _add_child_graph!(build_sub,capture_graph(build_body),CC.CUgraphNode[])
            pdeps=CC.CUgraphNode[cond_build]
            if mid!==nothing
                pdeps=CC.CUgraphNode[_add_child_graph!(maint_body,capture_graph(mid),pdeps)]
            end
            cond_prune,prune_sub=_add_conditional_node_raw!(maint_body,graph.ctx,h_prune[],pdeps)
            _add_child_graph!(prune_sub,capture_graph(prune_body),CC.CUgraphNode[])
            return first,CC.CUgraphNode[cond_maint]
        end
    end
    # Flat fallback (still fused into 1 setter launch, exact parity for build_implies_prune & mid)
    h_build=Ref{CC.CUgraphConditionalHandle}()
    h_maint=Ref{CC.CUgraphConditionalHandle}()
    CC.cuGraphConditionalHandleCreate(h_build,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
    CC.cuGraphConditionalHandleCreate(h_maint,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
    if build_implies_prune
        if extra_handle!==nothing
            CUDA.@cuda launch=false _device_set_nested_maint_extra_kernel!(h_maint[],h_build[],extra_handle,bflags,bi,pflags,pi)
            CUDA.synchronize()
            first=_capture_into!(graph,deps;streams) do
                prefix===nothing || prefix()
                CUDA.@cuda threads=1 blocks=1 _device_set_nested_maint_extra_kernel!(h_maint[],h_build[],extra_handle,bflags,bi,pflags,pi)
            end
        else
            CUDA.@cuda launch=false _device_set_nested_maint_condition_kernel!(h_maint[],h_build[],bflags,bi,pflags,pi)
            CUDA.synchronize()
            first=_capture_into!(graph,deps;streams) do
                prefix===nothing || prefix()
                CUDA.@cuda threads=1 blocks=1 _device_set_nested_maint_condition_kernel!(h_maint[],h_build[],bflags,bi,pflags,pi)
            end
        end
        cond_b,b_sub=_add_conditional_graph_deps!(graph,h_build[],first)
        _add_child_graph!(b_sub,capture_graph(build_body),CC.CUgraphNode[])
        cond_p,p_sub=_add_conditional_graph_deps!(graph,h_maint[],CC.CUgraphNode[cond_b])
        p_in=CC.CUgraphNode[]
        if mid!==nothing
            p_in=CC.CUgraphNode[_add_child_graph!(p_sub,capture_graph(mid),p_in)]
        end
        _add_child_graph!(p_sub,capture_graph(prune_body),p_in)
        return first,CC.CUgraphNode[cond_p]
    end
    h_prune=Ref{CC.CUgraphConditionalHandle}()
    CC.cuGraphConditionalHandleCreate(h_prune,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
    if mid!==nothing
        if extra_handle!==nothing
            CUDA.@cuda launch=false _device_set_nested_both_extra_kernel!(h_maint[],h_build[],h_prune[],extra_handle,bflags,bi,pflags,pi)
            CUDA.synchronize()
            first=_capture_into!(graph,deps;streams) do
                prefix===nothing || prefix()
                CUDA.@cuda threads=1 blocks=1 _device_set_nested_both_extra_kernel!(h_maint[],h_build[],h_prune[],extra_handle,bflags,bi,pflags,pi)
            end
        else
            CUDA.@cuda launch=false _device_set_nested_both_conditions_kernel!(h_maint[],h_build[],h_prune[],bflags,bi,pflags,pi)
            CUDA.synchronize()
            first=_capture_into!(graph,deps;streams) do
                prefix===nothing || prefix()
                CUDA.@cuda threads=1 blocks=1 _device_set_nested_both_conditions_kernel!(h_maint[],h_build[],h_prune[],bflags,bi,pflags,pi)
            end
        end
        cond_b,b_sub=_add_conditional_graph_deps!(graph,h_build[],first)
        _add_child_graph!(b_sub,capture_graph(build_body),CC.CUgraphNode[])
        cond_m,m_sub=_add_conditional_graph_deps!(graph,h_maint[],CC.CUgraphNode[cond_b])
        _add_child_graph!(m_sub,capture_graph(mid),CC.CUgraphNode[])
        cond_p,p_sub=_add_conditional_graph_deps!(graph,h_prune[],CC.CUgraphNode[cond_m])
        _add_child_graph!(p_sub,capture_graph(prune_body),CC.CUgraphNode[])
        return first,CC.CUgraphNode[cond_p]
    end
    if extra_handle!==nothing
        CUDA.@cuda launch=false _device_set_two_flag_extra_kernel!(h_build[],extra_handle,bflags,bi,h_prune[],pflags,pi)
        CUDA.synchronize()
        first=_capture_into!(graph,deps;streams) do
            prefix===nothing || prefix()
            CUDA.@cuda threads=1 blocks=1 _device_set_two_flag_extra_kernel!(h_build[],extra_handle,bflags,bi,h_prune[],pflags,pi)
        end
    else
        CUDA.@cuda launch=false _device_set_two_flag_conditions_kernel!(h_build[],bflags,bi,h_prune[],pflags,pi)
        CUDA.synchronize()
        first=_capture_into!(graph,deps;streams) do
            prefix===nothing || prefix()
            CUDA.@cuda threads=1 blocks=1 _device_set_two_flag_conditions_kernel!(h_build[],bflags,bi,h_prune[],pflags,pi)
        end
    end
    cond_b,b_sub=_add_conditional_graph_deps!(graph,h_build[],first)
    _add_child_graph!(b_sub,capture_graph(build_body),CC.CUgraphNode[])
    cond_p,p_sub=_add_conditional_graph_deps!(graph,h_prune[],CC.CUgraphNode[cond_b])
    _add_child_graph!(p_sub,capture_graph(prune_body),CC.CUgraphNode[])
    return first,CC.CUgraphNode[cond_p]
end

"""
    nested_flag_conditional_graph(prefix, build_flags, build_idx, build_body,
                                  prune_flags, prune_idx, prune_body, suffix;
                                  mid=nothing, build_implies_prune=true,
                                  parallel=nothing, parallel_after_prefix=true,
                                  parallel_high=false, side=nothing, join=nothing,
                                  allow_nested=true) -> CuGraph

Build a displacement-triggered maintenance CUDA graph nesting `cond_build` inside a single
outer `h_maint = build | prune` conditional handle, driven by one fused 1-launch setter.
On plain steps (`build == 0 && prune == 0`), the GPU evaluates a single conditional handle and
skips the entire maintenance branch; on prune/build steps, `build_body` runs iff `build != 0`,
followed by optional `mid` and `prune_body` (unconditionally inside `maint` when
`build_implies_prune=true`, or gated by a nested `h_prune` when `false`). Falls back cleanly
to a 1-setter flat 2-conditional graph when `!allow_nested` or on CUDA drivers `< 12.4`.
"""
function nested_flag_conditional_graph(prefix,bflags,bidx::Integer,build_body,
                                       pflags,pidx::Integer,prune_body,suffix;
                                       mid=nothing,build_implies_prune::Bool=true,
                                       parallel=nothing,parallel_after_prefix::Bool=true,
                                       parallel_high::Bool=false,side=nothing,join=nothing,
                                       allow_nested::Bool=true)
    CC=ConditionalCUDA
    graph=CUDA.CuGraph(); streams=_GraphCaptureStreams()
    first,maint_deps=_add_nested_maint_node!(graph,CC.CUgraphNode[],streams,prefix,
                                             bflags,bidx,build_body,pflags,pidx,prune_body;
                                             mid,build_implies_prune,allow_nested)
    pnodes=CC.CUgraphNode[]
    if parallel!==nothing
        pdeps=parallel_after_prefix ? first : CC.CUgraphNode[]
        pnodes=_capture_into!(graph,parallel,pdeps;high=parallel_high,streams)
    end
    snodes=suffix===nothing ? maint_deps : _capture_into!(graph,suffix,maint_deps;streams)
    deps=_merge_nodes(snodes,pnodes)
    if side!==nothing
        sdeps=parallel_after_prefix ? first : CC.CUgraphNode[]
        deps=_merge_nodes(deps,_capture_into!(graph,side,sdeps;streams))
    end
    join===nothing || _capture_into!(graph,join,deps;streams)
    return graph
end

"""
    flag_conditional_graph(sections, suffix; parallel=nothing, join=nothing,
                           parallel_after=0, side=nothing, parallel_high=false,
                           nested=true, build_implies_prune=false) -> CuGraph

Chain of `(prefix, flags, idx, body)` sections: each `prefix` (may be `nothing`) runs, then `body`
runs if and only if `flags[idx] != 0` on the device at that point (`flags = nothing`:
always, as its own node after the prefix — zero conditional overhead on host-scheduled `nstlist > 0`
steps); `suffix` (or `nothing`) follows the last section. When two adjacent conditional sections have
`prefix === nothing` on the second section and `nested=true`, they are automatically collapsed into
a single outer `h_maint = f1 | f2` nested conditional node with one fused setter launch.
`parallel` (a callable) is captured as a separate root node that runs concurrently with the whole
chain, and `join` runs after both. With `parallel_after = k` the parallel node waits for the prefix
of section `k`. `parallel_high`: the parallel node on the highest-priority stream.
Callables must be capture-safe and warmed; this captures but executes no GPU work.
"""
function flag_conditional_graph(sections,suffix;parallel=nothing,join=nothing,parallel_after::Integer=0,side=nothing,
                                parallel_high::Bool=false,nested::Bool=true,build_implies_prune::Bool=false)
    CC=ConditionalCUDA
    graph=CUDA.CuGraph(); streams=_GraphCaptureStreams()
    deps=CC.CUgraphNode[]; firsts=Vector{Vector{CC.CUgraphNode}}()
    ns=length(sections); si=1
    while si<=ns
        prefix,flags,idx,body=sections[si]
        if body===nothing   # a section without a decision: its prefix only
            first=prefix===nothing ? deps : _capture_into!(graph,prefix,deps;streams)
            push!(firsts,first); deps=first
            si+=1; continue
        end
        if flags===nothing  # host-known decision (`nstlist > 0`): unconditional, zero conditional overhead
            first=prefix===nothing ? deps : _capture_into!(graph,prefix,deps;streams)
            push!(firsts,first)
            deps=_capture_into!(graph,body,first;streams)
            si+=1; continue
        end
        # Automatically fuse adjacent conditional pair when second section has no unconditional prefix.
        if nested && si<ns
            p2,f2,i2,b2=sections[si+1]
            if p2===nothing && f2!==nothing && b2!==nothing
                first,mdeps=_add_nested_maint_node!(graph,deps,streams,prefix,
                                                    flags,idx,body,f2,i2,b2;
                                                    build_implies_prune,allow_nested=true)
                push!(firsts,first)
                push!(firsts,mdeps)
                deps=mdeps
                si+=2; continue
            end
        end
        handle=Ref{CC.CUgraphConditionalHandle}()
        CC.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CUDA.@cuda launch=false _device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
        CUDA.synchronize()
        first=_capture_into!(graph,deps;streams) do
            prefix===nothing || prefix()
            CUDA.@cuda threads=1 blocks=1 _device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
        end
        push!(firsts,first)
        conditional,b=_add_conditional_graph_deps!(graph,handle[],first)
        _add_child_graph!(b,capture_graph(body),CC.CUgraphNode[])
        deps=CC.CUgraphNode[conditional]
        si+=1
    end
    pairs_deps=deps
    pnodes=CC.CUgraphNode[]
    if parallel!==nothing
        pdeps=parallel_after>0 ? firsts[parallel_after] : CC.CUgraphNode[]
        pnodes=_capture_into!(graph,parallel,pdeps;high=parallel_high,streams)
    end
    snodes=suffix===nothing ? pairs_deps : _capture_into!(graph,suffix,pairs_deps;streams)
    deps=_merge_nodes(snodes,pnodes)
    if side!==nothing   # a further branch after the same prefix (or the root), joined like `parallel`
        sdeps=parallel_after>0 ? firsts[parallel_after] : CC.CUgraphNode[]
        deps=_merge_nodes(deps,_capture_into!(graph,side,sdeps;streams))
    end
    join===nothing || _capture_into!(graph,join,deps;streams)
    return graph
end
