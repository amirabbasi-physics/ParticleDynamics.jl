# Included in ParticleDynamics.DeviceEngine. Graph enqueue & launch wrappers
# for rigid-water and decoupled solute/constraint-cluster fast paths.

# Decoupled free-solute resolver: filters out ConstraintClusters atoms from any
# `(solute_ids, solute_imass)` pair (works with or without `RigidWaterFeature`).
function _cc_in_cluster_mask(ws)
    in_cc=falses(ws.nparticles)
    for st in ws.host_stars
        in_cc[Int(st.c)]=true
        for m in 1:Int(st.k)
            in_cc[Int(st.h[m])]=true
        end
    end
    for g in ws.host_general
        for a in g.atoms
            in_cc[Int(a)]=true
        end
    end
    return in_cc
end

function _solute_free_atoms(solute_ids,solute_imass,cc::ConstraintClustersFeature)
    ws=cc.ws
    cache=ws.free_cache
    if cache!==nothing && cache[1]===solute_ids
        return cache[2],cache[3]
    end
    sids_h=Array(solute_ids)
    sim_h=Array(solute_imass)
    in_cc=_cc_in_cluster_mask(ws)
    f_ids=Int32[]
    f_im=eltype(sim_h)[]
    @inbounds for i in eachindex(sids_h)
        a=sids_h[i]
        if !in_cc[Int(a)]
            push!(f_ids,a)
            push!(f_im,sim_h[i])
        end
    end
    free_ids=CuArray(f_ids)
    free_im=CuArray(f_im)
    ws.free_cache=(solute_ids,free_ids,free_im)
    return free_ids,free_im
end

function _dry_free_atoms(run,cc::ConstraintClustersFeature)
    ws=cc.ws
    mi=findfirst(f->f isa MassFeature,run.features)
    key=mi!==nothing ? run.features[mi].im : run.r[1]
    cache=ws.free_cache
    if cache!==nothing && cache[1]===key
        return cache[2],cache[3]
    end
    T=eltype(run.r[1]); N=length(run.r[1])
    in_cc=_cc_in_cluster_mask(ws)
    im_h=mi!==nothing ? Array(run.features[mi].im) : nothing
    scalar_im=inv(T(run.mass))
    f_ids=Int32[]; f_im=T[]
    @inbounds for a in 1:N
        if !in_cc[a]
            push!(f_ids,Int32(a))
            push!(f_im,im_h!==nothing ? im_h[a] : scalar_im)
        end
    end
    free_ids=CuArray(f_ids)
    free_im=CuArray(f_im)
    ws.free_cache=(key,free_ids,free_im)
    return free_ids,free_im
end

_get_cc_free_solute(rw::RigidWaterFeature,cc::ConstraintClustersFeature)=
    _solute_free_atoms(rw.solute_ids,rw.solute_imass,cc)

function refresh_rw_ekin!(run)
    th=run.thermostat
    ((rw_fast_path(run) || _dry_cluster_baoab_ok(run)) && th isa LangevinData) || return nothing
    N=length(run.v[1]); N==0 && return nothing
    mi=findfirst(f->f isa MassFeature,run.features)
    if mi!==nothing
        @cuda threads=256 blocks=cld(N,256) _refresh_rw_ekin_kernel!(
            th.Ekin,run.v...,run.features[mi].m,run.mass,Val(true))
    else
        @cuda threads=256 blocks=cld(N,256) _refresh_rw_ekin_kernel!(
            th.Ekin,run.v...,th.Ekin,run.mass,Val(false))
    end
    return nothing
end

"""W1 (+ the CSVR bath update unless `bath=false`): the whole drift phase of a fast-path step."""
function enqueue_rw_drift!(run;launch::Bool=true,bath::Bool=true,solute::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    T=eltype(run.r[1]); Tf=force_eltype(run); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run)
    un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    if _rw_use_mixed_df64(T,w,Tf)
        return _enqueue_rw_drift_mixed_df64!(run,w,rw,th,nw,nsol,sol,f_arg,lflags,lref0,lpref0,
            Float64(tb2),Float64(tp2),un,u!==nothing,lfixed,bath,pack_posq,launch)
    end
    use_df64=_rw_use_df64(T,w,Tf)
    use_warp=_rw_use_warp(T,w,Tf)
    f64=Val(_rw_settle_mode(T,w,Tf)===:f64); unif=Val(_rw_uniform(w))
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    if use_warp
        sc_df=RWC.make_settle_df64(w.settle)
        dfcfg=(sc_df,RWC.FloatFloat(dt64),RWC.FloatFloat(0.5*dt64),RWC.FloatFloat(inv_dt64),dtT,Float32(inv_dt64))
        posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
        if th isa LangevinData
            wdf=_make_water_baoab_df64(th.wconsts)
            lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,wdf,th.dq,th.dU,th.tags,th.seed)
            args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,f_arg,un,ws.geom,
                  dfcfg,lcfg,lflags,lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),
                  Val(u!==nothing),Val(lfixed),Val(sol),Val(th.track_thermo),Val(wdf.uniform),
                  Val(pack_posq),Val(charged),Val(use_df64))
            k=use_df64 ? (@cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state,_rw_baoab_drift_df64_kernel!,args...)) :
                         (@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_drift_df64_kernel!,args...))
            if launch
                thr,bl=_rw_df64_launch_cfg(k,nw,nsol,sol)
                k(ws.state,_rw_baoab_drift_df64_kernel!,args...;threads=thr,blocks=bl)
            end
            return nothing
        end
        csvr=th isa CSVRData
        csvr && nbaths(th)!=1 && error("Rigid-water fast path: one CSVR bath")
        bid,kacc,nacc=csvr ? (th.bath_id,th.kacc,th.nacc) : (w.status,lflags,w.status)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,f_arg,un,ws.geom,
              dfcfg,(bid,kacc,nacc),lflags,lref0,lpref0,posq_cfg,
              Float32(tb2),Float32(tp2),Val(csvr),Val(u!==nothing),Val(lfixed),Val(sol),
              Val(pack_posq),Val(charged),Val(use_df64))
        k=use_df64 ? (@cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state,_rw_drift_df64_kernel!,args...)) :
                     (@cuda launch=false NL._device_if_valid!(ws.state,_rw_drift_df64_kernel!,args...))
        if launch
            thr,bl=_rw_df64_launch_cfg(k,nw,nsol,sol)
            k(ws.state,_rw_drift_df64_kernel!,args...;threads=thr,blocks=bl)
        end
        if csvr && bath
            a2=_rw_bath_args(run)
            k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
            launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
        end
        return nothing
    end
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
              wcfg,lcfg,lflags,lref0,lpref0,tb2,tp2,
              Val(u!==nothing),Val(lfixed),f64,Val(sol),unif,Val(th.track_thermo))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return nothing
    end
    csvr=th isa CSVRData
    csvr && nbaths(th)!=1 && error("Rigid-water fast path: one CSVR bath")
    bid,kacc,nacc=csvr ? (th.bath_id,th.kacc,th.nacc) : (w.status,lflags,w.status)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
          wcfg,(bid,kacc,nacc),lflags,lref0,
          lpref0,tb2,tp2,Val(csvr),Val(u!==nothing),
          Val(lfixed),f64,Val(sol),unif)
    k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_drift_kernel!,args...)
    launch && k(ws.state,_rw_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    if csvr && bath
        a2=_rw_bath_args(run)
        k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
        launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
    end
    return nothing
end

# Decoupled solute-only drift launcher (no `RigidWaterFeature` dependency).
function enqueue_solute_drift!(run,solute_ids,solute_imass;sol_f64::Bool=eltype(run.r[1])===Float64,launch::Bool=true)
    nsol=length(solute_ids)
    nsol==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
        args=(ws.state,solute_ids,solute_imass,run.r,run.v,run.f,un,ws.geom,dtT,dt64,inv_dt64,
              lcfg,lflags,lref0,lpref0,tb2,tp2,
              Val(u!==nothing),Val(lfixed),Val(sol_f64),Val(th.track_thermo))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_solute_drift_kernel!,args...;threads=128,blocks=cld(nsol,128))
    else
        args=(ws.state,solute_ids,solute_imass,run.r,run.v,run.f,un,ws.geom,dtT,
              lflags,lref0,lpref0,tb2,tp2,
              Val(u!==nothing),Val(lfixed))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_drift_kernel!,args...)
        launch && k(ws.state,_rw_solute_drift_kernel!,args...;threads=128,blocks=cld(nsol,128))
    end
    return nothing
end

function enqueue_rw_solute_drift!(run;launch::Bool=true)
    rw=_rw_feature(run)
    return enqueue_solute_drift!(run,rw.solute_ids,rw.solute_imass;
        sol_f64=(_rw_settle_mode(eltype(run.r[1]),rw.ws,force_eltype(run))===:f64),launch)
end

"""The CSVR bath update of a fast-path step as its own graph branch: it only
produces the scale the final kick applies, so it runs beside the list decision, mesh and pair
force. Guarded by `_device_if_valid!` so a capacity overflow in a multi-step batch never runs
subsequent steps' bath updates with zeroed `kacc`/`nacc` and corrupts `scale[1]`."""
function enqueue_rw_bath!(run;launch::Bool=true)
    ws=run.neighbors
    a2=_rw_bath_args(run)
    k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
    launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
    return nothing
end

"""W2 (+ the CSVR report): the final kick of a fast-path step."""
function enqueue_rw_kick!(run;launch::Bool=true,advance::Bool=false,solute::Bool=true,write_ekin::Bool=true,
                          report::Bool=true,emit_report::Bool=report)
    T=eltype(run.r[1]); Tf=force_eltype(run); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    th=run.thermostat
    if _rw_use_mixed_df64(T,w,Tf)
        return _enqueue_rw_kick_mixed_df64!(run,w,rw,th,nw,nsol,sol,advance,write_ekin,report,emit_report,launch)
    end
    use_df64=_rw_use_df64(T,w,Tf); use_warp=_rw_use_warp(T,w,Tf)
    f64=Val(_rw_settle_mode(T,w,Tf)===:f64); unif=Val(_rw_uniform(w))
    if use_warp
        sc_df=RWC.make_settle_df64(w.settle)
        dtT=T(run.dt); h_df=RWC.FloatFloat(0.5*Float64(dtT))
        if th isa LangevinData
            args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
                  sc_df,h_df,dtT,th.dU,th.Ekin,Val(sol),Val(write_ekin),Val(th.track_thermo),Val(use_df64))
            wk=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
            k=@cuda launch=false wk(ws.state,_rw_baoab_kick_df64_kernel!,args...)
            if launch
                thr,bl=_rw_df64_launch_cfg(k,nw,nsol,sol)
                k(ws.state,_rw_baoab_kick_df64_kernel!,args...;threads=thr,blocks=bl)
            end
            return advance
        end
        csvr=th isa CSVRData
        sc,ek,kf,nf=csvr ? (th.scale,th.Ekin,th.kfull,th.nfull) : (run.r[1],run.r[1],run.r[1],w.status)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
              sc_df,h_df,dtT,(sc,ek,kf,nf),Val(csvr),Val(sol),Val(use_df64),Val(report))
        do_rep=csvr && emit_report
        wk=(advance && !do_rep) ? NL._device_if_valid_advance! : NL._device_if_valid!
        k=@cuda launch=false wk(ws.state,_rw_kick_df64_kernel!,args...)
        if launch
            thr,bl=_rw_df64_launch_cfg(k,nw,nsol,sol)
            k(ws.state,_rw_kick_df64_kernel!,args...;threads=thr,blocks=bl)
        end
        if do_rep
            a2=(th.kfull,th.nfull,th.kinetic)
            wr=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
            k2=@cuda launch=false wr(ws.state,_csvr_report_kernel!,a2...)
            launch && k2(ws.state,_csvr_report_kernel!,a2...;threads=32,blocks=1)
        end
        return advance
    end
    if th isa LangevinData
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
              w.settle,T(run.dt),th.dU,th.Ekin,f64,Val(sol),unif,Val(write_ekin),Val(th.track_thermo))
        wk=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k=@cuda launch=false wk(ws.state,_rw_baoab_kick_kernel!,args...)
        launch && k(ws.state,_rw_baoab_kick_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return advance
    end
    csvr=th isa CSVRData
    sc,ek,kf,nf=csvr ? (th.scale,th.Ekin,th.kfull,th.nfull) : (run.r[1],run.r[1],run.r[1],w.status)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
          w.settle,T(run.dt),(sc,ek,kf,nf),Val(csvr),f64,Val(sol),unif,Val(report))
    do_rep=csvr && emit_report
    wk=(advance && !do_rep) ? NL._device_if_valid_advance! : NL._device_if_valid!
    k=@cuda launch=false wk(ws.state,_rw_kick_kernel!,args...)
    launch && k(ws.state,_rw_kick_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    if do_rep
        a2=(th.kfull,th.nfull,th.kinetic)
        wr=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k2=@cuda launch=false wr(ws.state,_csvr_report_kernel!,a2...)
        launch && k2(ws.state,_csvr_report_kernel!,a2...;threads=32,blocks=1)
    end
    return advance
end

# Decoupled solute-only kick launcher (no `RigidWaterFeature` dependency).
function enqueue_solute_kick!(run,solute_ids,solute_imass;sol_f64::Bool=eltype(run.r[1])===Float64,
                              launch::Bool=true,write_ekin::Bool=true)
    nsol=length(solute_ids)
    nsol==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; th=run.thermostat
    if th isa LangevinData
        cc=_cc_feature(run)
        if cc!==nothing && (th.track_thermo || write_ekin)
            a1=(solute_ids,solute_imass,run.v,run.f,T(run.dt),th.dU,th.Ekin,Val(sol_f64),Val(false),Val(false))
            k1=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_kick_kernel!,a1...)
            launch && k1(ws.state,_rw_baoab_solute_kick_kernel!,a1...;threads=128,blocks=cld(nsol,128))
            _rattle_clusters!(run,cc;save_ref=true,launch)
            a2=(solute_ids,solute_imass,run.v,run.f,th.dU,th.Ekin,Val(write_ekin),Val(th.track_thermo))
            k2=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_post_rattle_kernel!,a2...)
            launch && k2(ws.state,_rw_baoab_solute_post_rattle_kernel!,a2...;threads=128,blocks=cld(nsol,128))
        else
            args=(solute_ids,solute_imass,run.v,run.f,T(run.dt),th.dU,th.Ekin,Val(sol_f64),Val(write_ekin),Val(th.track_thermo))
            k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_kick_kernel!,args...)
            launch && k(ws.state,_rw_baoab_solute_kick_kernel!,args...;threads=128,blocks=cld(nsol,128))
        end
    else
        args=(solute_ids,solute_imass,run.v,run.f,T(run.dt))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_kick_kernel!,args...)
        launch && k(ws.state,_rw_solute_kick_kernel!,args...;threads=128,blocks=cld(nsol,128))
    end
    return nothing
end

function enqueue_rw_solute_kick!(run;launch::Bool=true,write_ekin::Bool=true)
    rw=_rw_feature(run)
    return enqueue_solute_kick!(run,rw.solute_ids,rw.solute_imass;
        sol_f64=(_rw_settle_mode(eltype(run.r[1]),rw.ws,force_eltype(run))===:f64),launch,write_ekin)
end

"""Inter-step fused BAOAB water (+ optional free solute) kernel: executes `kick(t-1) + drift(t)`
in a single kernel launch (`DN_STEP` must already be advanced to `t`)."""
function enqueue_rw_baoab_fused_step!(run;launch::Bool=true,solute::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    T=eltype(run.r[1]); Tf=force_eltype(run); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run)
    un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    if _rw_use_mixed_df64(T,w,Tf)
        return _enqueue_rw_baoab_fused_mixed_df64!(run,w,rw,th,nw,nsol,sol,f_arg,un,u!==nothing,
            lflags,lref0,lpref0,Float64(tb2),Float64(tp2),lfixed,pack_posq,launch)
    end
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    use_df64=_rw_use_df64(T,w,Tf)
    if _rw_use_warp(T,w,Tf)
        sc_df=RWC.make_settle_df64(w.settle)
        dfcfg=(sc_df,RWC.FloatFloat(dt64),RWC.FloatFloat(0.5*dt64),RWC.FloatFloat(inv_dt64),dtT,Float32(inv_dt64))
        wdf=_make_water_baoab_df64(th.wconsts)
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,wdf,th.dq,th.dU,th.tags,th.seed)
        posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,f_arg,un,ws.geom,
              dfcfg,lcfg,lflags,lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),
              Val(u!==nothing),Val(lfixed),Val(sol),Val(th.track_thermo),Val(wdf.uniform),
              Val(pack_posq),Val(charged),Val(use_df64))
        cap64=!use_df64 && (u===nothing) && !th.track_thermo && wdf.uniform
        k=cap64 ? (@cuda launch=false maxregs=64 NL._device_if_valid!(ws.state,_rw_baoab_fused_step_df64_kernel!,args...)) :
                  (use_df64 ? (@cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state,_rw_baoab_fused_step_df64_kernel!,args...)) :
                              (@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_fused_step_df64_kernel!,args...)))
        if launch
            thr,bl=_rw_df64_launch_cfg(k,nw,nsol,sol)
            k(ws.state,_rw_baoab_fused_step_df64_kernel!,args...;threads=thr,blocks=bl)
        end
        return nothing
    end
    f64=Val(_rw_settle_mode(T,w,Tf)===:f64); unif=Val(_rw_uniform(w))
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,f_arg,un,ws.geom,
          wcfg,lcfg,lflags,lref0,lpref0,tb2,tp2,
          Val(u!==nothing),Val(lfixed),f64,Val(sol),unif,Val(th.track_thermo))
    k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_fused_step_kernel!,args...)
    launch && k(ws.state,_rw_baoab_fused_step_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    return nothing
end

"""Inter-step fused NVE / single-bath CSVR rigid-water (+ optional free solute) kernel:
executes `B2(t-1) + RATTLE(t-1) + B1(t) + A(t) + SETTLE(t)` (+ CSVR half-step K reduction)
in a single kernel launch."""
function enqueue_rw_vv_fused_step!(run;launch::Bool=true,solute::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    if _rw_feature_or_nothing(run)===nothing
        return run.thermostat isa NHCData ?
            enqueue_dry_nhc_fused_step!(run;launch,pack_posq,scatter) :
            enqueue_dry_vv_fused_step!(run;launch,pack_posq,scatter)
    end
    T=eltype(run.r[1]); Tf=force_eltype(run); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    eng=run.cluster.eng; th=run.thermostat
    csvr=th isa CSVRData
    csvr && nbaths(th)!=1 && error("Rigid-water inter-step fusion: one CSVR bath")
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    bid,sc_arr,kacc,nacc=csvr ? (th.bath_id,th.scale,th.kacc,th.nacc) : (w.status,run.r[1],lflags,w.status)
    if _rw_use_mixed_df64(T,w,Tf)
        return _enqueue_rw_vv_fused_mixed_df64!(run,w,rw,nw,nsol,sol,csvr,f_arg,un,u!==nothing,
            bid,sc_arr,kacc,nacc,lflags,lref0,lpref0,Float64(tb2),Float64(tp2),lfixed,pack_posq,launch)
    end
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    use_df64=_rw_use_df64(T,w,Tf)
    if _rw_use_warp(T,w,Tf)
        sc_df=RWC.make_settle_df64(w.settle)
        dfcfg=(sc_df,RWC.FloatFloat(dt64),RWC.FloatFloat(0.5*dt64),RWC.FloatFloat(inv_dt64),dtT,Float32(inv_dt64))
        posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,f_arg,un,ws.geom,
              dfcfg,(bid,sc_arr,kacc,nacc),lflags,lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),
              Val(csvr),Val(u!==nothing),Val(lfixed),Val(sol),Val(pack_posq),Val(charged),Val(use_df64))
        k=use_df64 ? (@cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state,_rw_vv_fused_step_df64_kernel!,args...)) :
                     (@cuda launch=false NL._device_if_valid!(ws.state,_rw_vv_fused_step_df64_kernel!,args...))
        if launch
            thr,bl=_rw_df64_launch_cfg(k,nw,nsol,sol)
            k(ws.state,_rw_vv_fused_step_df64_kernel!,args...;threads=thr,blocks=bl)
        end
        return nothing
    end
    f64=Val(_rw_settle_mode(T,w,Tf)===:f64); unif=Val(_rw_uniform(w))
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,f_arg,un,ws.geom,
          wcfg,(bid,sc_arr,kacc,nacc),lflags,lref0,lpref0,tb2,tp2,
          Val(csvr),Val(u!==nothing),Val(lfixed),f64,Val(sol),unif)
    k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_vv_fused_step_kernel!,args...)
    launch && k(ws.state,_rw_vv_fused_step_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    return nothing
end

"""Decoupled solute + ConstraintClusters constrained-BAOAB launcher (no
`RigidWaterFeature` dependency): executes `[B2+RATTLE when do_b2] + B1+RATTLE +
O+RATTLE + A1+A2+SHAKE` for star clusters (k=1..4), free solute, and general clusters."""
function enqueue_cc_baoab_fused_step!(run,cc::ConstraintClustersFeature,free_ids,free_imass;
                                      sol_f64::Bool=eltype(run.r[1])===Float64,
                                      do_b2::Bool=true,
                                      launch::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    cws=cc.ws; s=cws.stars; g=cws.general
    n123=s.k_offsets[4]-1
    s4,n4=CC.star_range(s,4)
    nfree=length(free_ids)
    (n123==0 && nfree==0 && n4==0 && g.n==0) && return nothing
    T=eltype(run.r[1]); Tf=force_eltype(run); ws=run.neighbors; eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    mode=_cc_mode(T,cws,Tf)
    use_df64=(mode===:df64)
    use_f64=(mode===:f64)
    hi_prec=(use_f64 || use_df64)
    P_hi=hi_prec ? Float64 : T
    tol_hi=P_hi===Float32 ? max(Float32(cws.tolerance),8.0f0*eps(Float32)) : P_hi(cws.tolerance)
    ctrl_hi=(tol_hi,cws.maxiter,dtT,dt64,inv_dt64,P_hi(inv_dt64))
    dsqs_hi=hi_prec ? CC.star_dsq(s) : CC.star_dsq32(s)
    invm_hi=hi_prec ? CC.star_invm(s) : CC.star_invm32(s)
    mi=findfirst(f->f isa MassFeature,run.features)
    per_mass=mi!==nothing
    im_arr=per_mass ? run.features[mi].im : run.r[1]
    scalar_im=inv(T(run.mass))
    lcfg_cc=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.dq,th.dU,th.tags,th.seed)
    topo=CC.star_topo(s)
    posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
    unw=Val(u!==nothing); fix=Val(lfixed); f64v=Val(hi_prec); sf64v=Val(sol_f64); pmv=Val(per_mass); trk=Val(th.track_thermo)
    pqv=Val(pack_posq); chv=Val(charged)
    if n123>0 || nfree>0
        if T===Float64 && Tf===Float32 && use_df64 && !sol_f64
            _enqueue_cc_baoab_mixed_warp!(run,cws,s,topo,free_ids,free_imass,im_arr,Float64(scalar_im),
                f_arg,un,lcfg_cc,lflags,lref0,lpref0,posq_cfg,Float64(tb2),Float64(tp2),dt64,inv_dt64,
                do_b2,launch,pmv,unw,fix,trk,pqv,chv)
        elseif T===Float32 && !use_f64 && !sol_f64
            s1,n1=CC.star_range(s,1); s2,n2=CC.star_range(s,2); s3,n3=CC.star_range(s,3)
            w1=cld(n1,16); w2=cld(n2,10); w3=cld(n3,8); wfree=cld(nfree,32)
            counts_w=(Int32(s1),Int32(n1),Int32(s2),Int32(n2),Int32(s3),Int32(n3),Int32(w1),Int32(w2),Int32(w3))
            dsqs_w=use_df64 ? CC.star_dsq_ff(s) : CC.star_dsq32(s)
            invm_w=use_df64 ? CC.star_invm_ff(s) : CC.star_invm32(s)
            tol_w=use_df64 ? max(Float32(cws.tolerance),1.0f-11) : max(Float32(cws.tolerance),8.0f0*eps(Float32))
            ctrl_w=(tol_w,cws.maxiter,dtT,dt64,inv_dt64,Float32(inv_dt64))
            args=(ws.state,topo,dsqs_w,invm_w,cws.status,free_ids,free_imass,im_arr,scalar_im,
                  run.r,run.v,f_arg,un,ws.geom,ctrl_w,lcfg_cc,lflags,
                  lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),counts_w,
                  pmv,unw,fix,trk,pqv,chv)
            wk=do_b2 ? _cc_baoab_fused_step_warp_kernel! : _cc_baoab_drift_warp_kernel!
            k=use_df64 ? (@cuda launch=false maxregs=RW_DF64_MAXREGS NL._device_if_valid!(ws.state,wk,args...)) :
                         (@cuda launch=false NL._device_if_valid!(ws.state,wk,args...))
            if launch
                thr,bl=_cc_warp_launch_cfg(k,w1+w2+w3+wfree)
                k(ws.state,wk,args...;threads=thr,blocks=bl)
            end
        else
            pad123=cld(n123,32)*32
            ntot=pad123+nfree
            args=(ws.state,topo,dsqs_hi,invm_hi,cws.status,free_ids,free_imass,im_arr,scalar_im,
                  run.r,run.v,f_arg,un,ws.geom,ctrl_hi,lcfg_cc,lflags,
                  lref0,lpref0,posq_cfg,tb2,tp2,Int32(n123),Int32(pad123),
                  f64v,sf64v,pmv,unw,fix,trk,pqv,chv)
            sk=do_b2 ? _cc_baoab_fused_step_kernel! : _cc_baoab_drift_step_kernel!
            k=@cuda launch=false NL._device_if_valid!(ws.state,sk,args...)
            launch && k(ws.state,sk,args...;threads=CC.STAR_THREADS,blocks=cld(ntot,CC.STAR_THREADS))
        end
    end
    if n4>0
        args4=(ws.state,topo,dsqs_hi,invm_hi,cws.status,im_arr,scalar_im,
               run.r,run.v,f_arg,un,ws.geom,ctrl_hi,lcfg_cc,lflags,
               lref0,lpref0,posq_cfg,tb2,tp2,Int32(s4),Int32(n4),
               f64v,sf64v,pmv,unw,fix,trk,pqv,chv)
        k4f=do_b2 ? _cc_baoab_fused_star4_kernel! : _cc_baoab_drift_star4_kernel!
        k4=@cuda launch=false NL._device_if_valid!(ws.state,k4f,args4...)
        launch && k4(ws.state,k4f,args4...;threads=CC.STAR_THREADS,blocks=cld(n4,CC.STAR_THREADS))
    end
    if g.n>0
        if _cc_gen_fused_smem_ok(g)
            thr_gf,bl_gf,cpb_gf=_cc_gen_fused_launch_cfg(g,hi_prec)
            mcfg=(im_arr,scalar_im)
            gctrl_f=(cws.tolerance,cws.maxiter,dtT,dt64,inv_dt64)
            lcfg_list=(lflags,lref0,lpref0,posq_cfg,tb2,tp2)
            agf=(ws.state,CC.gen_topo(g),cws.status,Int32(s.n),cpb_gf,
                 mcfg,run.r,run.v,f_arg,un,ws.geom,gctrl_f,lcfg_cc,lcfg_list,
                 f64v,sf64v,pmv,unw,fix,trk,pqv,chv)
            kgff=do_b2 ? _cc_general_baoab_fused_step_kernel! : _cc_general_baoab_drift_step_kernel!
            kgf=@cuda launch=false NL._device_if_valid!(ws.state,kgff,agf...)
            launch && kgf(ws.state,kgff,agf...;threads=thr_gf,blocks=bl_gf)
        else
            ng_thr=max(g.total_atoms,g.n)
            bl_ga=cld(g.total_atoms,128); bl_gt=cld(ng_thr,128)
            thr_g,bl_gn=CC.gen_launch_cfg(g)
            ag_rat=(CC.gen_topo(g),CC.gen_bufs(g),cws.status,Int32(s.n),run.r,run.v,ws.geom,cws.tolerance,cws.maxiter)
            kg_rat=@cuda launch=false NL._device_if_valid!(ws.state,CC._rattle_general_kernel!,ag_rat...)
            fuse_b21=do_b2 && !th.track_thermo
            if do_b2
                ag1=(g.atoms,CC.gen_refs(g),im_arr,scalar_im,run.r,run.v,f_arg,dtT,sf64v,pmv,Val(fuse_b21))
                kg1=@cuda launch=false NL._device_if_valid!(ws.state,_cc_general_kick_save_kernel!,ag1...)
                launch && kg1(ws.state,_cc_general_kick_save_kernel!,ag1...;threads=128,blocks=bl_ga)
                launch && kg_rat(ws.state,CC._rattle_general_kernel!,ag_rat...;threads=thr_g,blocks=bl_gn)
            else
                ag0=(g.atoms,CC.gen_refs(g),run.r)
                kg0=@cuda launch=false NL._device_if_valid!(ws.state,_cc_general_save_ref_kernel!,ag0...)
                launch && kg0(ws.state,_cc_general_save_ref_kernel!,ag0...;threads=128,blocks=bl_ga)
            end
            if !fuse_b21
                ag_b1=(ws.state,cws.status,Int32(s.n),do_b2 ? Int32(g.n) : Int32(0),g.atoms,im_arr,scalar_im,
                       run.v,run.f,dtT,th.dU,sf64v,pmv,Val(do_b2 && th.track_thermo))
                kg_b1=@cuda launch=false NL._device_if_valid!(ws.state,_cc_general_b1_kernel!,ag_b1...)
                launch && kg_b1(ws.state,_cc_general_b1_kernel!,ag_b1...;threads=128,blocks=bl_gt)
                launch && kg_rat(ws.state,CC._rattle_general_kernel!,ag_rat...;threads=thr_g,blocks=bl_gn)
            end
            ag_o=(ws.state,cws.status,Int32(s.n),Int32(g.n),g.atoms,th.v1_buf,
                  run.v,run.f,lcfg_cc,sf64v,trk)
            kg_o=@cuda launch=false NL._device_if_valid!(ws.state,_cc_general_o_save_v1_kernel!,ag_o...)
            launch && kg_o(ws.state,_cc_general_o_save_v1_kernel!,ag_o...;threads=128,blocks=bl_gt)
            launch && kg_rat(ws.state,CC._rattle_general_kernel!,ag_rat...;threads=thr_g,blocks=bl_gn)
            ag_a=(ws.state,cws.status,Int32(s.n),Int32(g.n),g.atoms,th.v1_buf,
                  run.r,run.v,un,ws.geom,dtT,dt64,inv_dt64,lcfg_cc,sf64v,unw,trk)
            kg_a=@cuda launch=false NL._device_if_valid!(ws.state,_cc_general_a12_kernel!,ag_a...)
            launch && kg_a(ws.state,_cc_general_a12_kernel!,ag_a...;threads=128,blocks=bl_gt)
            gctrl=(cws.tolerance,cws.maxiter,dt64)
            ag4=(CC.gen_topo(g),CC.gen_bufs(g),cws.status,Int32(s.n),run.r,run.v,un,ws.geom,gctrl,Val(true),unw)
            kg4=@cuda launch=false NL._device_if_valid!(ws.state,CC._shake_general_kernel!,ag4...)
            launch && kg4(ws.state,CC._shake_general_kernel!,ag4...;threads=thr_g,blocks=bl_gn)
            ag5=(ws.state,cws.status,Int32(s.n),Int32(g.n),g.atoms,run.r,ws.geom,
                 lflags,lref0,lpref0,posq_cfg,tb2,tp2,fix,pqv,chv)
            kg5=@cuda launch=false NL._device_if_valid!(ws.state,_cc_general_post_shake_kernel!,ag5...)
            launch && kg5(ws.state,_cc_general_post_shake_kernel!,ag5...;threads=128,blocks=bl_gt)
        end
    end
    return nothing
end

function enqueue_cc_baoab_fused_step!(run,cc::ConstraintClustersFeature;do_b2::Bool=true,launch::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    rw=_rw_feature_or_nothing(run)
    T=eltype(run.r[1]); Tf=force_eltype(run)
    if rw!==nothing
        free_ids,free_imass=_solute_free_atoms(rw.solute_ids,rw.solute_imass,cc)
        sol_f64=(_rw_settle_mode(T,rw.ws,Tf)===:f64)
    else
        # Dry-system path (no rigid water): all non-constrained atoms are free solute
        free_ids,free_imass=_dry_free_atoms(run,cc)
        sol_f64=(T===Float64 && Tf===Float64)
    end
    return enqueue_cc_baoab_fused_step!(run,cc,free_ids,free_imass;sol_f64,do_b2,launch,pack_posq,scatter)
end

enqueue_cc_baoab_drift!(run,cc::ConstraintClustersFeature;launch::Bool=true,pack_posq::Bool=false)=
    enqueue_cc_baoab_fused_step!(run,cc;do_b2=false,launch,pack_posq,scatter=0)

"""Inter-step fused BAOAB launcher for dry unconstrained cluster systems (`rw === nothing`,
`cc === nothing`): executes `B2(t-1) + B1(t) + O(t, DN_STEP) + A1(t) + A2(t)` plus
optional Float32 `posq` packing and displacement/non-finite flag reduction in one kernel."""
function enqueue_dry_baoab_fused_step!(run;launch::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    N=length(run.r[1]); N==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; L=eng.list; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    dtT=T(run.dt); inv_dtT=inv(dtT)
    mi=findfirst(f->f isa MassFeature,run.features)
    per_mass=mi!==nothing
    im_arr=per_mass ? run.features[mi].im : run.r[1]
    scalar_im=inv(T(run.mass))
    lcfg_cc=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.dq,th.dU,th.tags,th.seed)
    posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
    sup=_cluster_super_size(eng)
    args=(ws.state,L.perm,L.counts,sup,im_arr,scalar_im,run.r,run.v,f_arg,un,ws.geom,dtT,inv_dtT,
          lcfg_cc,lflags,lref0,lpref0,posq_cfg,tb2,tp2,
          Val(per_mass),Val(u!==nothing),Val(lfixed),Val(th.track_thermo),
          Val(pack_posq),Val(charged))
    k=@cuda launch=false NL._device_if_valid!(ws.state,_dry_baoab_fused_step_kernel!,args...)
    launch && k(ws.state,_dry_baoab_fused_step_kernel!,args...;threads=256,blocks=cld(max(L.nslot,1),256))
    return nothing
end

function _compile_batch_fused!(run,scatter_mode::Int=0)
    sc_modes=scatter_mode==0 ? (0,) : (0,scatter_mode)
    fp=_can_fuse_posq(run,run.cluster)
    if _vv_interstep_fusable(run)
        cc=_cc_feature(run)
        use_mega=cc!==nothing && _can_mega_interstep(run)
        for sc in sc_modes
            if use_mega
                enqueue_mega_vv_fused_step!(run,cc;launch=false,pack_posq=false,scatter=sc)
                fp && enqueue_mega_vv_fused_step!(run,cc;launch=false,pack_posq=true,scatter=sc)
            elseif cc!==nothing
                enqueue_rw_vv_fused_step!(run;launch=false,solute=false,pack_posq=false,scatter=sc)
                enqueue_cc_vv_step!(run,cc;do_b2=true,launch=false,pack_posq=false,scatter=sc)
                if fp
                    enqueue_rw_vv_fused_step!(run;launch=false,solute=false,pack_posq=true,scatter=sc)
                    enqueue_cc_vv_step!(run,cc;do_b2=true,launch=false,pack_posq=true,scatter=sc)
                end
            else
                enqueue_rw_vv_fused_step!(run;launch=false,solute=true,pack_posq=false,scatter=sc)
                fp && enqueue_rw_vv_fused_step!(run;launch=false,solute=true,pack_posq=true,scatter=sc)
            end
        end
        return nothing
    end
    _baoab_interstep_fusable(run) || return nothing
    cc=_cc_feature(run)
    has_rw=rw_fast_path(run)
    use_mega=has_rw && cc!==nothing && _can_mega_interstep(run)
    for sc in sc_modes
        if use_mega
            enqueue_mega_baoab_fused_step!(run,cc;launch=false,pack_posq=false,scatter=sc)
            fp && enqueue_mega_baoab_fused_step!(run,cc;launch=false,pack_posq=true,scatter=sc)
        elseif cc!==nothing
            has_rw && enqueue_rw_baoab_fused_step!(run;launch=false,solute=false,pack_posq=false,scatter=sc)
            enqueue_cc_baoab_fused_step!(run,cc;launch=false,pack_posq=false,scatter=sc)
            if fp
                has_rw && enqueue_rw_baoab_fused_step!(run;launch=false,solute=false,pack_posq=true,scatter=sc)
                enqueue_cc_baoab_fused_step!(run,cc;launch=false,pack_posq=true,scatter=sc)
            end
        elseif has_rw
            enqueue_rw_baoab_fused_step!(run;launch=false,solute=true,pack_posq=false,scatter=sc)
            fp && enqueue_rw_baoab_fused_step!(run;launch=false,solute=true,pack_posq=true,scatter=sc)
        else
            enqueue_dry_baoab_fused_step!(run;launch=false,pack_posq=false,scatter=sc)
            fp && enqueue_dry_baoab_fused_step!(run;launch=false,pack_posq=true,scatter=sc)
        end
    end
    return nothing
end

# Generic `slot_of`-coalesced constraint group ordering (Component 11.3):
# orders rigid-water triples by `slot_of[O]` and ConstraintClusters star ranges
# by `slot_of[center]` on cluster rebuild for spatially coalesced `fc_i64`/`posq` accesses.
function reorder_waters_by_slot!(w,slot_of)
    (slot_of===nothing || isempty(w.atoms)) && return w
    if w.settle.uniform_mass && isdefined(ClusterPairs,:sort_groups_by_slot!)
        ClusterPairs.sort_groups_by_slot!(w.atoms,slot_of)
        return w
    end
    ah=Array(w.atoms); sh=Array(slot_of)
    keys=Vector{Int32}(undef,length(ah))
    @inbounds for i in eachindex(ah)
        keys[i]=sh[Int(ah[i][1])]
    end
    p=sortperm(keys)
    copyto!(w.atoms,ah[p])
    if !w.settle.uniform_mass
        imh=Array(w.inverse_masses)
        copyto!(w.inverse_masses,imh[p])
    end
    return w
end

function reorder_constraints_by_slot!(run)
    run.cluster===nothing && return nothing
    slot_of=run.cluster.eng.list.slot_of
    slot_of===nothing && return nothing
    rw=_rw_feature_or_nothing(run)
    rw!==nothing && reorder_waters_by_slot!(rw.ws,slot_of)
    cc=_cc_feature(run)
    cc!==nothing && CC.reorder_clusters_by_slot!(cc.ws,slot_of)
    return nothing
end

include("MixedDF64Launchers.jl")
include("MegaInterstepHelpers.jl")
include("MegaInterstepKernel.jl")
include("MegaInterstepVVKernel.jl")
