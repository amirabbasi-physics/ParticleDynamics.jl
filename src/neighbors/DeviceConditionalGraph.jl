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

function _add_conditional_graph_deps!(parent::CUDA.CuGraph,handle,deps::AbstractVector{ConditionalCUDA.CUgraphNode})
    CC=ConditionalCUDA
    deps_u=_dedup_nodes(deps)
    params=Ref(CC.CUgraphNodeParams(ntuple(_->UInt8(0),256)))
    node=Ref{CC.CUgraphNode}()
    GC.@preserve params parent deps_u begin
        p=Base.unsafe_convert(Ptr{CC.CUgraphNodeParams},params)
        p.type=CC.CU_GRAPH_NODE_TYPE_CONDITIONAL
        p.conditional=CC.CUDA_CONDITIONAL_NODE_PARAMS(handle,CC.CU_GRAPH_COND_TYPE_IF,
            UInt32(1),C_NULL,Base.unsafe_convert(CC.CUcontext,parent.ctx))
        CC.cuGraphAddNode_v2(node,parent,deps_u,C_NULL,length(deps_u),params)
        # The DRIVER supplies this array. It is not caller-allocated storage,
        # and neither it nor the body graph must be independently destroyed.
        body=unsafe_load(params[].conditional.phGraph_out)
        return node[],body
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

"""
    flag_conditional_graph(sections, suffix; parallel=nothing, join=nothing) -> CuGraph

Chain of `(prefix, flags, idx, body)` sections: each `prefix` runs, then `body`
runs if and only if `flags[idx] != 0` on the device at that point (`flags = nothing`:
always, as its own node after the prefix); `suffix` (or `nothing`) follows the last section. Used by the cluster-pair backend,
whose step has two device decisions (rebuild, prune). `parallel` (a callable)
is captured as a separate root node that runs concurrently with the whole
chain, and `join` runs after both (the mesh transform overlaps the list
maintenance and pair pass; the gather joins). With `parallel_after = k` the
parallel node waits for the prefix of section `k` (engine steps: the drift). Every part is captured on its own
fresh stream, so no array changes stream ownership inside a capture.
`parallel_high`: the parallel node on the highest-priority stream (honored by graphs instantiated with
node priorities).
Callables must be capture-safe and warmed; this captures but executes no GPU work.
"""
function flag_conditional_graph(sections,suffix;parallel=nothing,join=nothing,parallel_after::Integer=0,side=nothing,
                                parallel_high::Bool=false)
    CC=ConditionalCUDA
    graph=CUDA.CuGraph(); streams=_GraphCaptureStreams()
    deps=CC.CUgraphNode[]; firsts=Vector{Vector{CC.CUgraphNode}}()
    for (prefix,flags,idx,body) in sections
        if body===nothing   # a section without a decision: its prefix only
            first=_capture_into!(graph,prefix,deps;streams)
            push!(firsts,first); deps=first
            continue
        end
        if flags===nothing  # a decision the host knows (host-scheduled steps): the body follows unconditionally
            first=_capture_into!(graph,prefix,deps;streams)
            push!(firsts,first)
            deps=_capture_into!(graph,body,first;streams)
            continue
        end
        handle=Ref{CC.CUgraphConditionalHandle}()
        CC.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CUDA.@cuda launch=false _device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
        CUDA.synchronize()
        first=_capture_into!(graph,deps;streams) do
            prefix()
            CUDA.@cuda threads=1 blocks=1 _device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
        end
        push!(firsts,first)
        conditional,b=_add_conditional_graph_deps!(graph,handle[],first)
        _add_child_graph!(b,capture_graph(body),CC.CUgraphNode[])
        deps=CC.CUgraphNode[conditional]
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
