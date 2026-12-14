# Included in ParticleDynamics.DeviceEngine. Cluster-pair backend scheduling:
# eager `cluster_forces!`, step section builder `cluster_step_parts`, RESPA/ext
# kernel precompilers, and host-scheduled fixed-interval predicates.

function _compile_respa_kernels!(run,b::ClusterBackend)
    _respa_active(b) || return nothing
    T=eltype(run.f[1]); ws=run.neighbors; r=run.r; geom=ws.geom; M=b.mts_interval
    _enqueue_respa_zero3!(ws,b.f_slow;launch=false,guarded=true)
    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T);launch=false,guarded=true)
    _has_mesh(b) || return nothing
    L=b.eng.list
    use_sbh=_MESH_HAS_SBH || _DISP_HAS_SBH || _DISP_SLOT_HAS_SBH || _DUAL_HAS_SBH
    sbh_v=use_sbh ? (L.sbhx,L.sbhy,L.sbhz) : nothing
    pq_pairs=CP._use_f32_shift_active(b.eng) ?
        ((nothing,nothing,nothing,nothing),(L.posq,b.eng.dispersion ? L.s6 : nothing,(L.sbcx,L.sbcy,L.sbcz),sbh_v)) :
        ((nothing,nothing,nothing,nothing),)
    sets=_gather_sets(b) ? (false,true) : (false,)
    for (pq,s6,bcv,sbhv) in pq_pairs, sc in (1,M), st in sets, en in (false,true)
        _mesh_gather!(b,r,run.f,run.energy,en,b.order;geom,set=st,posq=pq,s6_slot=s6,bc=bcv,sbh=sbhv,f_scale=sc,launch=false)
    end
    if _mesh_gather_fc_ok(b)
        fc_out=CP._slot_forces(b.eng); fc_scale=_slot_force_scale(b.eng)
        s6_2_v=b.dw2!==nothing ? _list_s6_2(L) : nothing
        for (pq,s6,bcv,sbhv) in pq_pairs, sc in (1,M)
            _mesh_gather!(b,r,run.f,run.energy,false,b.order;geom,set=false,posq=pq,s6_slot=s6,
                          s6_2_slot=pq===nothing ? nothing : s6_2_v,bc=bcv,sbh=sbhv,
                          f_scale=sc,fc_out,fc_scale,launch=false)
        end
    end
    return nothing
end

function _compile_cluster_ext_kernels!(run,b::ClusterBackend)
    eng=b.eng; L=eng.list; r=run.r; ws=run.neighbors; geom=ws.geom
    if length(r)==3 && (!b.replace_pairs || b.replaces_sr_coul)
        has_b=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
        s14_done=has_b && enqueue_bonded_fc_all!(run,b;launch=false,include_static14=(!b.replace_pairs && b.static14!==nothing))
        !b.replace_pairs && b.static14!==nothing && !s14_done && _enqueue_static14_fc!(eng,r...,b.q,b.typ,b.static14;geom,launch=false)
    end
    if b.replace_pairs
        _enqueue_zero_f_ev!(ws,run.f,run.energy,run.virial,true;launch=false,guarded=true)
    end
    if any_aux_dof(run)
        features_aux_drift_reduce!(run,run.dt;launch=false)
        features_aux_drift_apply!(run,run.dt;launch=false)
        features_aux_kick!(run,run.dt;launch=false)
        features_aux_fused_step_reduce!(run,run.dt;launch=false)
        features_aux_fused_step_apply!(run,run.dt;launch=false)
        if _aux_can_inline_q(run)
            features_aux_drift_apply!(run,run.dt;launch=false,inline_q=true)
            features_aux_fused_step_apply!(run,run.dt;launch=false,inline_q=true)
        end
    end
    any_pre_mesh(run) && features_pre_mesh!(run;launch=false)
    any_post_mesh(run) && features_post_mesh!(run;launch=false)
    if _has_mesh(b) && _mesh_gather_fc_ok(b)
        fc_out=CP._slot_forces(eng); fc_scale=_slot_force_scale(eng)
        use_sbh=_MESH_HAS_SBH || _DISP_HAS_SBH || _DISP_SLOT_HAS_SBH || _DUAL_HAS_SBH
        sbh_v=use_sbh ? (L.sbhx,L.sbhy,L.sbhz) : nothing
        s6_2_v=b.dw2!==nothing ? _list_s6_2(L) : nothing
        _mesh_gather!(b,r,run.f,run.energy,false,b.order;geom,set=false,fc_out,fc_scale,launch=false)
        if CP._use_f32_shift_active(eng)
            _mesh_gather!(b,r,run.f,run.energy,false,b.order;geom,set=false,posq=L.posq,
                          s6_slot=eng.dispersion ? L.s6 : nothing,s6_2_slot=s6_2_v,
                          bc=(L.sbcx,L.sbcy,L.sbcz),sbh=sbh_v,
                          fc_out,fc_scale,launch=false)
        end
    end
    if b.dw2!==nothing && b.tri===nothing && b.dsolver!==nothing
        ds=b.dsolver; T=eltype(ds.ws.grid)
        @cuda launch=false _scale_arr_kernel!(ds.ws.grid,T(-1))
        @cuda launch=false _scale_arr_kernel!(ds.ws.acc,-1.0)
        @cuda launch=false _fix_rank2_pass2_kernel!(run.energy,b.dw2,geom,1.0)
        b.Vglobal!==nothing && (@cuda launch=false _fix_rank2_virial_kernel!(b.Vglobal,geom,1.0))
    end
    return nothing
end

function _respa_sync_f_slow_after_mc!(run,b::ClusterBackend)
    _respa_active(b) || return nothing
    r=run.r; geom=run.neighbors.geom
    if _has_mesh(b)
        _mesh_transform!(b,r,false,b.spread_order;geom,virial=false)
        if _gather_sets(b)
            _mesh_gather!(b,r,b.f_slow,run.energy,false,b.order;geom,set=true)
        else
            _enqueue_respa_zero3!(run.neighbors,b.f_slow;guarded=false)
            _mesh_gather!(b,r,b.f_slow,run.energy,false,b.order;geom,set=false)
        end
    else
        _enqueue_respa_zero3!(run.neighbors,b.f_slow;guarded=false)
    end
    if b.has_outer_ext
        ext=_ext_feature(run)
        ext!==nothing && enqueue_ext_outer!(_run_with_f(run,b.f_slow),ext;energy=false,virial=false,accum_mode=:add)
    end
    b.respa_phase=0
    return nothing
end

"""Short- and long-range forces at the current coordinates, eager (construction,
evaluation outside `step!`). Ends with forces (energies, virials) in the run's buffers."""
function cluster_forces!(run,b::ClusterBackend;energy::Bool=false,skip_ext_pairs::Bool=false)
    eng=b.eng; r=run.r; L=eng.list; geom=run.neighbors.geom
    CP.enqueue_decide!(eng,r...;fixed=false)
    c=Array(L.counts)
    if c[CP.CL_BUILD]!=0
        CP.enqueue_build!(eng,r...)
        while CP.ensure_capacity!(L)
            CP.enqueue_build!(eng,r...)
        end
    end
    _validate_static_14!(b)
    CP._pack!(eng,r...,b.q,b.typ)
    any_pre_mesh(run) && features_pre_mesh!(run)
    if c[CP.CL_PRUNE]!=0
        CP.enqueue_prune!(eng,r...;mark=true)
        while CP.ensure_capacity!(L)
            CP.enqueue_build!(eng,r...)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng,r...)
            end
            _validate_static_14!(b)
            CP._pack!(eng,r...,b.q,b.typ)
            any_pre_mesh(run) && features_pre_mesh!(run)
            CP.enqueue_prune!(eng,r...;mark=true)
        end
    elseif _has_exact_edge_lists(eng)
        CP.enqueue_build_all_edges!(L;only_exact=true,geom=geom)
        while CP.ensure_capacity!(L)
            CP.enqueue_build_all_edges!(L;only_exact=true,geom=geom)
        end
    end
    in_rlist=_exclusions_within_rlist(run,b)
    sdata=CP._is_custom_pair(eng) ? CP.cluster_pair_step_data(eng.pf,run) : nothing
    if b.replace_pairs
        ext=_ext_feature(run)
        if !b.replaces_sr_coul
            CP.enqueue_pairs!(eng,energy,Val(false);step_data=sdata)
            _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,energy;add=false)
            _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,energy;trace=false,in_rlist,static14=b.static14,step_data=sdata,geom)
            !skip_ext_pairs && ext!==nothing &&
                enqueue_ext_pairs!(run,ext;energy,virial=energy,accum_mode=:add,respa_active=_respa_active(b))
        else
            _enqueue_zero_f_ev!(run.neighbors,run.f,run.energy,run.virial,energy;guarded=false)
            !skip_ext_pairs && ext!==nothing &&
                enqueue_ext_pairs!(run,ext;energy,virial=energy,accum_mode=:set,respa_active=_respa_active(b))
        end
    else
        CP.enqueue_pairs!(eng,energy,Val(false);step_data=sdata)
        _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,energy;add=false)
        _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,energy;trace=false,in_rlist,static14=b.static14,step_data=sdata,geom)
    end
    if _has_mesh(b)
        order=CP.mesh_order(eng)
        _sync_mesh_perm!(b)
        copyto!(b.order,order)
        _mesh_transform!(b,r,energy,b.spread_order;geom)
        if _respa_active(b)
            if !energy && _gather_sets(b)
                _mesh_gather!(b,r,b.f_slow,run.energy,false,order;geom,set=true)
            else
                _enqueue_respa_zero3!(run.neighbors,b.f_slow;guarded=false)
                _mesh_gather!(b,r,b.f_slow,run.energy,energy,order;geom,set=false)
            end
        else
            _mesh_gather!(b,r,run.f,run.energy,energy,order;geom)
        end
    elseif _respa_active(b) && b.has_outer_ext
        _enqueue_respa_zero3!(run.neighbors,b.f_slow;guarded=false)
    end
    if _respa_active(b)
        if b.has_outer_ext
            ext=_ext_feature(run)
            ext!==nothing && enqueue_ext_outer!(_run_with_f(run,b.f_slow),ext;energy,virial=energy,accum_mode=:add)
        end
        _enqueue_respa_axpy3!(run.neighbors,run.f,b.f_slow,one(eltype(run.f[1]));guarded=false)
    end
    any_post_mesh(run) && features_post_mesh!(run)
    b.respa_phase=0
    return nothing
end

# Legacy scatter fuse mode predicate (preserved for existing test contracts).
function _cluster_scatter_fuse_mode(run,b::ClusterBackend;skip_mesh::Bool=false)
    b.replace_pairs && return 0
    eng=b.eng
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    if _has_mesh(b) && !skip_mesh
        (_gather_sets(b) && engine_config().mesh_parallel) ? 1 : 0
    else
        has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
        if !has_bonded && !has_exc
            return 2
        elseif engine_config().mesh_parallel && !any(f->f isa ExternalPotentialFeature,run.features)
            return 1
        end
        return 0
    end
end

# Per-step scatter fuse mode accounting for `direct_gather_fc`, `bonded_to_fc`,
# concurrent `:additive` external potentials, and concurrent `:replace_pairs`.
# Returns 2 (pure `fc`, zero `run.f` read/write) or 1 (`run.f + fc` fused in interstep).
function _step_scatter_fuse_mode(run,b::ClusterBackend;skip_mesh::Bool=false,no_build::Bool=false)
    mp=engine_config().mesh_parallel
    has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
    has_freeze=_has_freeze_spring_af(run)
    ext=_ext_feature(run)
    if b.replace_pairs
        (b.replaces_sr_coul && mp && !has_freeze && !any_post_mesh(run)) || return 0
        rp_has_add=ext!==nothing && any(p -> SC.external_force_mode(p)===:additive,SC._each_external_potential(ext.pot))
        rp_has_add && return 0
        want_mesh=_has_mesh(b) && !skip_mesh
        dg_fc=want_mesh && no_build && _mesh_gather_fc_ok(b)
        (want_mesh && !dg_fc) && return 0
        bf_fc=has_bonded && length(run.r)==3
        return (dg_fc || bf_fc) ? 1 : 0
    end
    eng=b.eng
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    exc_in_f=has_exc && b.static14===nothing
    ext_add=ext!==nothing && ext.capturable && ext.mode===:additive
    ext_to_fc=ext_add && mp && ext.supports_slot_forces && !any_post_mesh(run)
    ext_conc_f=ext_add && !ext_to_fc && mp && !has_freeze && !any_post_mesh(run) && !exc_in_f &&
               length(run.r)==3 && (!(_has_mesh(b) && !skip_mesh) || (no_build && _mesh_gather_fc_ok(b)))
    other_af=ext_to_fc ? has_freeze : _has_nonbonded_after_force(run)
    if _has_mesh(b) && !skip_mesh
        if no_build && mp && _mesh_gather_fc_ok(b) && !any_post_mesh(run) && !exc_in_f
            !other_af && return 2
            ext_conc_f && return 1
        end
        return (_gather_sets(b) && mp) ? 1 : 0
    else
        if !other_af && ((!has_bonded && !has_exc) || (mp && !exc_in_f && length(run.r)==3))
            return 2
        elseif ext_conc_f || (mp && ext===nothing)
            return 1
        end
        return 0
    end
end

# Exact adaptive displacement-triggered lists (`nstlist == 0`) check every step
# so no particle near `0.5 * prune_buffer` / `0.5 * skin` can cross without pruning.
@inline _plain_check_cadence(run,b::ClusterBackend,heun::Bool,keep::Bool)=1

function cluster_step_parts(run,b::ClusterBackend;energy::Bool,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,known::Symbol=:none,allow_exc_post::Bool=false,
                            skip_pack::Bool=false,skip_drift::Bool=false,skip_scatter::Bool=false,
                            hoist_kcopy::Bool=false,precleared::Bool=false,split_mesh_post::Bool=false,
                            split_crescale_infl::Bool=false,respa_role::Symbol=:none,
                            opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS,prune_no_build::Bool=false,
                            skip_check::Bool=false,aux_inline_q::Bool=false)
    eng=b.eng; L=eng.list; ws=run.neighbors; r=run.r; th=run.thermostat; geom=ws.geom
    heun=th isa BrownianData && th.midpoint
    respa_role in (:none,:first,:mid,:internal_outer,:last) ||
        throw(ArgumentError("Unknown respa_role: :$respa_role"))
    is_respa=respa_role!==:none && _respa_active(b)
    M=is_respa ? b.mts_interval : 1
    inner_step=is_respa && (respa_role===:first || respa_role===:mid)
    outer_int=is_respa && respa_role===:internal_outer
    do_mesh=_has_mesh(b) && (!inner_step || energy || virial)
    do_outer_ext=b.has_outer_ext && (!inner_step || energy || virial)
    do_slow=do_mesh || do_outer_ext
    save_f_slow=is_respa && do_slow && (!outer_int || do_outer_ext || virial || energy)
    inner_mesh_only=inner_step && do_slow
    mesh_f_scale=(outer_int && !save_f_slow) ? M : 1
    keep=any(needs_neighbors,run.features)
    split=keep && th isa LangevinData && _split_baoa(run,th)
    hs=host_scheduled(run)
    (fast && !hs) && throw(ArgumentError("fast cluster steps need host-scheduled fixed list intervals"))
    known in (:none,:prune,:build) || throw(ArgumentError("known must be :none, :prune or :build"))
    (known!==:none && !(hs && !fast && resume==0 && !heun && !keep)) &&
        throw(ArgumentError("known-schedule cluster steps need host-scheduled steps"))
    fast_eff=fast || (skip_check && L.nstlist==0 && !event && !heun && !keep && resume==0 && known===:none)
    no_build=fast_eff || (prune_no_build && known===:prune)
    has_pre_mesh=aux_inline_q ? any_nonaux_pre_mesh(run) : any_pre_mesh(run)
    has_post_mesh=any_post_mesh(run)
    self_pack=!skip_drift && !skip_pack && rw_fast_path(run) && _can_fuse_posq(run,b) && _rw_self_pack_ok(run) && !event && !heun && !keep && resume==0 && known!==:build
    ev_pack=event && !heun && !keep && resume==0 && known!==:build && _can_fuse_posq(run,b) &&
            (b.barostat isa DeviceCRescale && _crescale_can_pack_posq(b.barostat))
    do_skip_pack=skip_pack || self_pack || ev_pack
    # Coalesced LDG.128 L.posq + LDG.32 L.s6 direct mesh input on fast, prune_no_build, event+ev_pack, AND plain steps!
    use_posq_mesh=(no_build || (L.nstlist==0 && known===:none)) && do_skip_pack &&
                  CP._use_f32_shift_active(eng) && (!event || ev_pack) && !heun && !keep && resume==0
    mesh_after_build=do_mesh && use_posq_mesh && !no_build && !has_pre_mesh
    hstep=hs ? (ws.state,NL.DN_STEP) : nothing
    decide=() -> CP.enqueue_decide!(eng,r...;step=hstep)
    fused_disp=(rw_fast_path(run) && (_cc_feature(run)===nothing || L.nstlist>0 || skip_drift)) ||
               (skip_drift && (_dry_cluster_baoab_ok(run) || _dry_cluster_nve_ok(run) ||
                               _dry_cluster_csvr_ok(run) || _dry_cluster_nhc_ok(run)))
    d0=fused_disp && !event ? () -> CP.enqueue_decide_only!(eng;step=hstep) : decide
    dstep=no_build ? (() -> nothing) : d0
    edecide=() -> decide_policy!(ws,r,Val(run.rebuild_policy))
    has_ex_build=eng.exo!==nothing && L.npmax>0 && length(eng.exj)>0
    s14_ok_arg=(has_ex_build && b.static14!==nothing) ? b.static14.static_ok : nothing
    build(k)=() -> begin
        NL.mark_section!(ws,k)
        CP.enqueue_build!(eng,r...;save_ref=(L.nstlist==0),typ=b.typ,q=b.q,fuse_static=true,
                          static_ok=s14_ok_arg,err_state=ws.state,err_sec=Int64(0))
        ((!do_mesh && _has_mesh(b)) || mesh_after_build) && _kcopy_mesh_order_perm!(b,true)
        (b.static14!==nothing && !has_ex_build) && _validate_static_14!(b)
        features_after_rebuild!(run)
    end
    ebuild(k)=() -> (NL.mark_section!(ws,k); enqueue_rebuild!(run;reorder=false))
    pack_aabb=(known===:prune) && !do_skip_pack && !heun && CP._use_f32_shift_active(eng)
    prune_inline_err=(eltype(L.xs)===Float32) && ((L.c_size==Int32(4)) || (CP._use_f32_shift_active(eng) && L.slow_cap>0))
    pack(sample::Bool)=() -> begin
        sample && features_position_sample!(run)
        do_skip_pack || CP._pack_coords!(eng,r...,b.q;aabb=pack_aabb)
        has_pre_mesh && features_pre_mesh!(run;skip_aux=aux_inline_q)
    end
    mc_baro=b.barostat isa DeviceMonteCarloBarostat ? b.barostat : nothing
    prune(sec::Int)=() -> begin
        CP.enqueue_prune!(eng,r...;mark=(mc_baro!==nothing ? true : nothing),aabb_ready=pack_aabb,err_state=ws.state,err_sec=Int64(sec))
        mc_baro!==nothing && (@cuda threads=1 blocks=1 _mc_mark_prune_box_kernel!(mc_baro.buf,geom))
        prune_inline_err || (@cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts,Int64(sec)))
        nothing
    end
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=(need_coul || need_lj) && !b.replace_pairs
    has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
    ext=_ext_feature(run)
    has_freeze=_has_freeze_spring_af(run)
    mp=engine_config().mesh_parallel
    rp_sr_coul=b.replace_pairs && b.replaces_sr_coul
    rp_has_add=b.replace_pairs && ext!==nothing &&
        any(p -> SC.external_force_mode(p)===:additive && (!is_respa || SC.respa_level(p)!==:outer),
            SC._each_external_potential(ext.pot))
    rp_accepts_set=rp_sr_coul && ext!==nothing &&
        _first_ext_accepts_set(ext,run,p -> SC.external_force_mode(p)===:replace_pairs && (!is_respa || SC.respa_level(p)!==:outer))
    direct_gather_fc=do_mesh && _gather_sets(b) && !save_f_slow && (!b.replace_pairs || rp_sr_coul) &&
                     no_build && !energy && !virial && _mesh_gather_fc_ok(b) &&
                     !heun && !keep && resume==0 && mp && !has_post_mesh
    early=do_mesh && _gather_sets(b) && !save_f_slow && (!b.replace_pairs || direct_gather_fc)
    early_slow=save_f_slow && do_mesh && _gather_sets(b) && !energy
    early_any=early || early_slow
    bonded_fc_ok=!energy && !virial && !heun && !keep && resume==0 && (!b.replace_pairs || rp_sr_coul) &&
                 mp && length(r)==3
    bonded_terms_to_fc=bonded_fc_ok && has_bonded
    static14_to_fc=bonded_fc_ok && has_exc && b.static14!==nothing
    use_bonded_fc=bonded_terms_to_fc || static14_to_fc
    exc_writes_f=has_exc && !static14_to_fc
    bonded_writes_f=has_bonded && !bonded_terms_to_fc
    ext_add_active=!b.replace_pairs && ext!==nothing && ext.capturable && ext.mode===:additive &&
        (!is_respa || any(p -> SC.respa_level(p)!==:outer,SC._each_external_potential(ext.pot)))
    ext_add_to_fc=ext_add_active && ext.supports_slot_forces && !energy && !virial && !heun &&
        !keep && resume==0 && mp && !has_post_mesh
    ext_add_conc_f=ext_add_active && !ext_add_to_fc && !save_f_slow && (!do_mesh || direct_gather_fc) &&
        !exc_writes_f && !bonded_writes_f && !has_freeze && !energy && !virial && !heun &&
        !keep && resume==0 && mp && !has_post_mesh
    ext_add_conc=ext_add_to_fc || ext_add_conc_f
    other_af=ext_add_conc ? has_freeze : _has_nonbonded_after_force(run)
    overlap_ok=early && !b.replace_pairs && !direct_gather_fc && !energy && !virial && !heun && !keep && resume==0 && mp
    inner_fused_bio=skip_scatter && !do_mesh && !b.replace_pairs && (bonded_writes_f || exc_writes_f) &&
                    !energy && !virial && !event && !heun && !keep && resume==0 && mp &&
                    ext===nothing && (!exc_writes_f || no_build || allow_exc_post)
    overlap_af=(overlap_ok || inner_fused_bio) && (other_af || bonded_writes_f)
    overlap_exc_inline=(overlap_ok || inner_fused_bio) && no_build && exc_writes_f
    overlap_exc_post_build=(overlap_ok || inner_fused_bio) && !no_build && exc_writes_f && allow_exc_post
    all_in_fc=!b.replace_pairs && !save_f_slow && (!do_mesh || direct_gather_fc) &&
              !exc_writes_f && !bonded_writes_f && !other_af && !ext_add_conc_f
    rp_uses_fc=rp_sr_coul && (direct_gather_fc || bonded_terms_to_fc) && (!do_mesh || direct_gather_fc)
    rp_can_skip_scatter=rp_uses_fc && !save_f_slow && !energy && !virial && !heun && !keep &&
                        resume==0 && !has_post_mesh && !has_freeze && !rp_has_add
    do_skip_scatter=skip_scatter && !save_f_slow && !energy && !virial && !heun && !keep && resume==0 &&
                    ((!b.replace_pairs && (all_in_fc || ext_add_conc_f || overlap_ok || inner_fused_bio)) || rp_can_skip_scatter)
    do_hoist_kcopy=hoist_kcopy && do_mesh && !no_build && !mesh_after_build && early_any && !heun && !keep && resume==0 && mp
    sdata=CP._is_custom_pair(eng) ? CP.cluster_pair_step_data(eng.pf,run) : nothing
    exc_pass=() -> _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,false;trace=false,in_rlist,static14=b.static14,step_data=sdata,geom)
    scatter(e::Bool;add::Bool=false,sec::Int=1)=() -> begin
        _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,e;add,err_state=ws.state,err_sec=Int64(sec))
        if !b.replace_pairs && !(static14_to_fc || overlap_exc_inline || overlap_exc_post_build)
            _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,e;trace=virial,in_rlist,static14=b.static14,step_data=sdata,geom)
        end
        nothing
    end
    need_exact_edges=_has_exact_edge_lists(eng) && (fast_eff || known===:none)
    exact_edges_fn(sec::Int)=() -> (CP.enqueue_build_all_edges!(L;only_exact=true,geom=geom);
                                    @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts,Int64(sec)))
    pairs(e::Bool;scattered::Bool=true,sec::Int=1)=() -> begin
        need_exact_edges && exact_edges_fn(sec)()
        if b.replace_pairs
            vtr_ext=virial ? eng.vtrace : nothing
            if !b.replaces_sr_coul
                CP.enqueue_pairs!(eng,e,Val(false);trace=virial,step_data=sdata)
                _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,e;add=false,err_state=ws.state,err_sec=Int64(sec))
                _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,e;trace=virial,in_rlist,static14=b.static14,step_data=sdata,geom)
                ext!==nothing && enqueue_ext_pairs!(run,ext;energy=e,virial=e,vtrace=vtr_ext,accum_mode=:add,respa_active=is_respa)
            else
                (e || !rp_accepts_set) && _enqueue_zero_f_ev!(ws,run.f,run.energy,run.virial,e)
                ext!==nothing && enqueue_ext_pairs!(run,ext;energy=e,virial=e,vtrace=vtr_ext,accum_mode=:set,respa_active=is_respa)
            end
        else
            CP.enqueue_pairs!(eng,e,Val(false);trace=virial,step_data=sdata)
            scattered && scatter(e;sec)()
        end
        nothing
    end
    m_posq=use_posq_mesh ? L.posq : nothing
    m_s6=(use_posq_mesh && eng.dispersion) ? L.s6 : nothing
    m_s6_2=(use_posq_mesh && b.dw2!==nothing) ? _list_s6_2(L) : nothing
    m_bc=use_posq_mesh ? (L.sbcx,L.sbcy,L.sbcz) : nothing
    m_sbh=(use_posq_mesh && (_MESH_HAS_SBH || _DISP_HAS_SBH || _DISP_SLOT_HAS_SBH || _DUAL_HAS_SBH)) ? (L.sbhx,L.sbhy,L.sbhz) : nothing
    fc_tgt=direct_gather_fc ? CP._slot_forces(eng) : nothing
    fc_sc=direct_gather_fc ? _slot_force_scale(eng) : 0.0f0
    gather(e::Bool;set::Bool=false)=() -> (do_mesh && begin
        if save_f_slow
            set || _enqueue_respa_zero3!(ws,b.f_slow)
            _mesh_gather!(b,r,b.f_slow,run.energy,e,b.order;geom,set,posq=m_posq,s6_slot=m_s6,s6_2_slot=m_s6_2,bc=m_bc,sbh=m_sbh)
        elseif direct_gather_fc
            _mesh_gather!(b,r,run.f,run.energy,false,b.order;geom,set=false,posq=m_posq,s6_slot=m_s6,s6_2_slot=m_s6_2,bc=m_bc,sbh=m_sbh,
                          f_scale=mesh_f_scale,fc_out=fc_tgt,fc_scale=fc_sc)
        else
            _mesh_gather!(b,r,run.f,run.energy,e,b.order;geom,set,posq=m_posq,s6_slot=m_s6,s6_2_slot=m_s6_2,bc=m_bc,sbh=m_sbh,f_scale=mesh_f_scale)
        end
        (virial && !e) && _store_trace_virial!(b;geom)
    end; nothing)
    transform(e::Bool;conc::Bool=mp)=() -> _mesh_transform!(b,r,e || virial,b.spread_order;geom,precleared,posq=m_posq,s6_slot=m_s6,s6_2_slot=m_s6_2,bc=m_bc,sbh=m_sbh,concurrent=conc)
    mesh_post_fn=(overlap_af || overlap_exc_inline) ? (() -> begin
        if overlap_af
            bonded_terms_to_fc ? _features_after_force_nonbonded!(run;energy=false,skip_ext=ext_add_conc) : features_after_force!(run;energy=false)
        end
        overlap_exc_inline && exc_pass()
        nothing
    end) : nothing
    function mesh(e::Bool;final::Bool=false)
        if !do_mesh
            return (final && inner_fused_bio) ? (() -> begin
                _enqueue_respa_zero3!(ws,run.f)
                mesh_post_fn===nothing || mesh_post_fn()
                nothing
            end) : nothing
        end
        (final && early_any) || return transform(e)
        if split_crescale_infl && event && _can_hidden_grid_clear(b)
            sp_fn=() -> _mesh_transform!(b,r,e || virial,b.spread_order;geom,part=:pre_solve,concurrent=mp)
            fg_fn=() -> (_mesh_transform!(b,r,e || virial,b.spread_order;geom,part=:post_solve,concurrent=mp); gather(e;set=!direct_gather_fc)(); nothing)
            return (sp_fn,fg_fn,mesh_post_fn)
        elseif split_mesh_post
            tg_fn=() -> (transform(e)(); gather(e;set=!direct_gather_fc)(); nothing)
            return (tg_fn,mesh_post_fn)
        end
        return () -> begin
            transform(e)()
            gather(e;set=!direct_gather_fc)()
            mesh_post_fn===nothing || mesh_post_fn()
            nothing
        end
    end
    sections=Any[]; marks=Int[]; resumes=Any[]
    function rebuild!(prefix,kind)
        n=count(!iszero,marks)+1
        if kind===:cluster
            push!(sections,(prefix,known===:build ? nothing : L.counts,CP.CL_BUILD,no_build ? nothing : build(n)))
            push!(resumes,decide)
        else
            push!(sections,(prefix,ws.state,NL.DN_REQUEST,ebuild(n))); push!(resumes,() -> nothing)
        end
        push!(marks,n)
    end
    pruning!(prefix)=begin
        sec=max(count(!iszero,marks),1)
        push!(sections,(prefix,known===:none ? L.counts : nothing,CP.CL_PRUNE,fast_eff ? nothing : prune(sec)))
        push!(marks,0); push!(resumes,nothing)
    end
    sidebath=rw_fast_path(run) && th isa CSVRData && !event && !split && !keep && !heun && resume==0
    event && (split || keep) && throw(ArgumentError(
        "Device pressure control does not support collision counting or the split BAOA family"))
    if split
        rebuild!(() -> (enqueue_ba!(run,th); features_after_position!(run); edecide()),:ell)
        rebuild!(() -> (features_position_sample!(run); enqueue_oa!(run,th); features_after_position!(run); edecide()),:ell)
        rebuild!(decide,:cluster)
    elseif keep && !heun
        rebuild!(() -> (enqueue_drift!(run;opts); edecide()),:ell)
        rebuild!(decide,:cluster)
    else
        event && (heun && throw(ArgumentError("Device pressure control does not support Euler–Heun runs")))
        cr_infl=!(split_crescale_infl && do_mesh && b.barostat isa DeviceCRescale)
        rebuild!(() -> (enqueue_drift!(run;csvr=!sidebath,pack_posq=self_pack,opts); (skip_drift && event && rw_fast_path(run) && th isa CSVRData) && enqueue_rw_bath!(run); event && enqueue_crescale!(run,b;influence=cr_infl,pack_posq=ev_pack); dstep()),:cluster)
    end
    pruning!(pack(!heun))
    if heun
        midpoint_force=() -> begin
            pairs(false;scattered=true,sec=1)()
            m=mesh(false); m===nothing || m()
            gather(false)()
            features_after_force!(run;energy=false)
            has_post_mesh && features_post_mesh!(run)
        end
        final_move=() -> (enqueue_bd_step!(run,th); features_after_position!(run))
        if keep
            rebuild!(() -> (midpoint_force(); final_move(); edecide()),:ell)
            rebuild!(decide,:cluster)
        else
            rebuild!(() -> (midpoint_force(); final_move(); decide()),:cluster)
        end
        pruning!(pack(true))
    end
    after=length(sections)-1
    last_sec=max(count(!iszero,marks),1)
    if resume>0
        i=findfirst(==(resume),marks)
        i===nothing && error("Device engine recovery: no rebuild section $resume in this step")
        sections=[(resumes[i],sections[i][2],sections[i][3],sections[i][4]),sections[i+1:end]...]
        after-=i-1
    end
    need_join_scatter=!do_skip_scatter && ((!b.replace_pairs && (early || use_bonded_fc || direct_gather_fc || ext_add_conc)) || rp_uses_fc)
    need_join_gather=do_mesh && !early && !early_slow
    need_join_kcopy=do_mesh && !no_build && !do_hoist_kcopy && !mesh_after_build
    need_join_af=!overlap_af && (bonded_terms_to_fc ? (b.replace_pairs ? (has_freeze || rp_has_add) : other_af) :
                                 (b.replace_pairs ? (has_bonded || has_freeze || rp_has_add) : (has_bonded || other_af)))
    need_join_aux_kick=!opts.cc_skip_kick && any_aux_dof(run)
    empty_join=do_skip_scatter && opts.cc_skip_kick && !save_f_slow && !energy && !virial &&
               !need_join_scatter && !need_join_gather && !need_join_kcopy &&
               !need_join_af && !do_outer_ext && !has_post_mesh && !need_join_aux_kick
    T=eltype(run.f[1])
    join=empty_join ? nothing : () -> begin
        if need_join_scatter
            scatter(energy;add=(early && !direct_gather_fc) || inner_fused_bio || ext_add_conc_f || rp_uses_fc,sec=last_sec)()
        end
        need_join_gather && gather(energy)()
        need_join_kcopy && _kcopy_mesh_order_perm!(b,known===:build)
        if need_join_af
            vtr_af=virial ? eng.vtrace : nothing
            if bonded_terms_to_fc
                _features_after_force_nonbonded!(run;energy,virial=energy,vtrace=vtr_af,skip_ext=ext_add_conc)
            else
                features_after_force!(run;energy,virial=energy,vtrace=vtr_af)
            end
        end
        if do_outer_ext && save_f_slow
            do_mesh || _enqueue_respa_zero3!(ws,b.f_slow)
            ext=_ext_feature(run)
            ext!==nothing && enqueue_ext_outer!(_run_with_f(run,b.f_slow),ext;energy,virial=energy,
                                                vtrace=(virial ? eng.vtrace : nothing),accum_mode=:add)
        end
        has_post_mesh && features_post_mesh!(run)
        if save_f_slow
            has_vir_obs=(energy || virial) && _has_barostat(run)
            if inner_mesh_only
                if has_vir_obs
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T))
                    energy && enqueue_virial_sample!(run,b)
                    virial && !energy && enqueue_virial_trace_sample!(run,b)
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,-one(T))
                end
            else
                if has_vir_obs
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T))
                    energy && enqueue_virial_sample!(run,b)
                    virial && !energy && enqueue_virial_trace_sample!(run,b)
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,T(M-1))
                else
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,T(M))
                end
            end
        else
            energy && enqueue_virial_sample!(run,b)
            virial && !energy && enqueue_virial_trace_sample!(run,b)
        end
        folded=enqueue_kick!(run;advance=quiet_after_kick(run,energy),
            report=energy || !csvr_lazy_report(run),opts)
        need_join_aux_kick && features_aux_kick!(run,run.dt)
        _features_after_kick!(run;energy,opts)
        folded || NL.advance_device_neighbor_step!(ws)
        if energy
            if save_f_slow
                if inner_mesh_only
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T))
                    enqueue_observables!(run)
                    run.sample_hook!==nothing && run.sample_hook()
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,-one(T))
                else
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,T(-(M-1)))
                    enqueue_observables!(run)
                    run.sample_hook!==nothing && run.sample_hook()
                end
            else
                enqueue_observables!(run)
                run.sample_hook!==nothing && run.sample_hook()
            end
        end
    end
    bonded_fc_fn=use_bonded_fc ? (() -> begin
        s14_done=bonded_terms_to_fc && enqueue_bonded_fc_all!(run,b;include_static14=static14_to_fc)
        static14_to_fc && !s14_done && _enqueue_static14_fc!(eng,r...,b.q,b.typ,b.static14;geom)
        nothing
    end) : nothing
    ext_add_fn=ext_add_conc ? (() -> enqueue_ext_additive_concurrent!(run,ext;respa_active=is_respa,
        fc_out=ext_add_to_fc ? CP._slot_forces(eng) : nothing,
        fc_scale=ext_add_to_fc ? _slot_force_scale(eng) : 0.0f0)) : nothing
    side=sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    exc_post=overlap_exc_post_build ? exc_pass : nothing
    pairs_scattered=!early && !do_skip_scatter && !use_bonded_fc && !direct_gather_fc && !ext_add_conc
    return sections,pairs(energy;scattered=pairs_scattered,sec=last_sec),mesh(energy;final=true),join,after,side,exc_post,
           bonded_fc_fn,mesh_after_build,ext_add_fn
end

_csvr_lazy_report(cluster,thermostat,features)=cluster!==nothing &&
    cluster.barostat===nothing && thermostat isa CSVRData &&
    all(f->f isa MassFeature || f isa UnwrapFeature ||
           (f isa ExternalPotentialFeature && f.capturable) || has_aux_dof(f),features)
csvr_lazy_report(run)=run.csvr_lazy_report

quiet_after_kick(run,energy::Bool)=all(f->f isa RigidWaterFeature ? (rw_fast_path(run) && !energy) :
    (f isa Union{UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature} ||
     (f isa ExternalPotentialFeature && f.capturable) || has_aux_dof(f)),run.features)

host_scheduled(run)=run.cluster!==nothing &&
    (nl=CP.engine_nstlist(run.cluster.eng); np=CP.engine_nstprune(run.cluster.eng); nl>0 && np>0 && nl%np==0) &&
    !any(needs_neighbors,run.features) && !(run.thermostat isa BrownianData && run.thermostat.midpoint)
scheduled_step(run,device_step::Integer)=device_step%CP.engine_nstprune(run.cluster.eng)==0
build_step(run,device_step::Integer)=device_step%CP.engine_nstlist(run.cluster.eng)==0
