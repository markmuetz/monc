  ! K4b's body after its loads (qm, te, qi set; k, c, mc, dgo private): included by the fused K4 and by the
  ! unfused K4b (casim_warm_pt_step.inc), so both use one text.
        do iq=1, CASIM_PT_NQ
          te(iq)=te(iq)+qm(iq)- qi(iq)-dq(k,c,iq)*dt
          te(iq)=te(iq)/dt
          tend(k,c,iq)=te(iq)
        end do
#ifdef CASIM_GPU_DEBUG
        if (.not. all(abs(te) < huge(1.0_wp))) print '(A,2I6,6ES12.4,/,6ES12.4,/,6ES12.4,/,ES12.4)', 'CASIMPT_DBG K4', k, c, &
             te, qm, qi, dt
#endif
        if (k == 1) then
          ws_pc(c,1) = ws_pc(c,1) * inv_allsubs
          ws_pc(c,2) = ws_pc(c,2) * inv_allsubs
#if CASIM_PT_NQ == 12
            ws_pc(c,3) = ws_pc(c,3) * inv_allsubs
            ws_pc(c,4) = ws_pc(c,4) * inv_allsubs
            ws_pc(c,5) = ws_pc(c,5) * inv_allsubs
#endif
          ws_pc(c,2) = ws_pc(c,1) + ws_pc(c,2)
          surf(c,1)=ws_pc(c,1); surf(c,2)=ws_pc(c,2)
#if CASIM_PT_NQ == 12
            ws_pc(c,4) = ws_pc(c,3) + ws_pc(c,4) + ws_pc(c,5)
            surf(c,3)=ws_pc(c,4); surf(c,4)=ws_pc(c,5)
#endif
        end if
        keep1=nsubsteps == 1 .and. nsubseds == 1   ! loop-private actual (see stl)
        ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
        if (dgo) then
          dgl(4)=dg(k,c,4); dgl(7)=dg(k,c,7); dgl(8)=dg(k,c,8)
          call pt_dg_cond(keep1, dgl(4), 1.0_wp/m_exner(k,mc), &
               dgl(7), dgl(8))
          dg(k,c,4)=dgl(4); dg(k,c,7)=dgl(7); dg(k,c,8)=dgl(8)
        end if
