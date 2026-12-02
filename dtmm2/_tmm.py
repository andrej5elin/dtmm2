#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Low level stuff and numba optimization for the tmm module
"""

from dtmm2.conf import NCDTYPE,NFDTYPE, NUDTYPE,  FDTYPE, NUMBA_TARGET, \
                        NUMBA_CACHE, NUMBA_FASTMATH

from dtmm2.rotation import  _calc_rotations_uniaxial, _calc_rotations, _rotate_diagonal_tensor, _rotate_tensor
from dtmm2._linalg import _dotr2m, _dotjr2, _cross
from dtmm2._linalg import _dotmm4,_addmms4, _inv4x4, _dotmm24, _dotmm64, _dotmd
from dtmm2.rotation import _rotate_field_columns,_rotate_field_rows, _rotate_matrix

import numba as nb
import numpy as np
import math

# free space impedance
Z0 = 376.73031366857 

sqrt = np.sqrt

#set to 0.5 or 1.        
POYNTING_NORM = 0.5
  
#: absolute tolerance for eigenvalues to be considered equal (degenerate solution)              
ATOL = 1e-6

@nb.njit([(NFDTYPE,NCDTYPE[:],NCDTYPE[:,:])])                                                                
def _auxiliary_matrix_eps(beta,eps,Lm):
    """Computes all elements of the 4x4 auxiliary matrix L for propagation in the
    xz plane in non-magnetic systems (Eq. 54 [Petelin])
    
    Electric permitivity tensor is assumed to be symmetric, while relative 
    permeability is unity. 
    
    If Lm is set to a shape of 6x4, it also computes the elements of Pz matrix 
    (Eq. 19), that is, (Hz,Ez) = Pz @ (Ex,Hy,Ey,Hx). The first and last row of 
    the auxiliary matrix are the first and second row of the Pz matrix, the inner part
    is the Lm matrix.
    """
    #copy in case we are reusing eps memory for output
    eps0 = eps[0]
    eps1 = eps[1]
    eps2 = eps[2]
    if len(eps) == 6:
        eps3 = eps[3]
        eps4 = eps[4]
        eps5 = eps[5]
    else:
        eps3 = NCDTYPE(0.)
        eps4 = NCDTYPE(0.) 
        eps5 = NCDTYPE(0.)
    
    eps2m = 1./eps2
    
    eps4eps2m = eps4*eps2m
    eps5eps2m = eps5*eps2m
    
    if len(Lm) == 2:
        e0 = -eps4eps2m #eps_zx/eps_zz
        e1 = -beta*eps2m
        e2 = -eps5eps2m #eps_zy/eps_zz    
        Lm[0,0] = 0.
        Lm[0,1] = 0.
        Lm[0,2] = beta
        Lm[0,3] = 0.
        Lm[1,0] = e0
        Lm[1,1] = e1
        Lm[1,2] = e2
        Lm[1,3] = 0. 
        return
    
    #Lm[0,0] = (-beta*eps4eps2m)
    d11 = (-beta*eps4eps2m)
    #Lm[0,1] = 1.-beta*beta*eps2m
    d12 = 1.-beta*beta*eps2m
    #Lm[0,2] = (-beta*eps5eps2m)
    d13 = (-beta*eps5eps2m)
    #Lm[0,3] = 0.
    d14 = 0.
    #Lm[1,0] = eps0- eps4*eps4eps2m
    d21 = eps0- eps4*eps4eps2m
    #Lm[1,1] = Lm[0,0]
    d22 = d11
    #Lm[1,2] = eps3- eps5*eps4eps2m
    d23 = eps3- eps5*eps4eps2m
    #Lm[1,3] = 0.
    d24 = 0.
    #Lm[2,0] = 0.
    d31 = 0.
    #Lm[2,1] = 0.
    d32 = 0.
    #Lm[2,2] = 0.
    d33 = 0.
    #Lm[2,3] = -1. 
    d34 = -1.
    #Lm[3,0] = (-1.0*Lm[1,2])
    d41 = -d23
    #Lm[3,1] = (-1.0*Lm[0,2])
    d42 = -d13
    #Lm[3,2] = beta * beta + eps5*eps5eps2m - eps1  
    d43 = beta * beta + eps5*eps5eps2m - eps1  
    #Lm[3,3] = 0. 
    d44 = 0.
    
    if len(Lm) == 4:   
        Lm[0,0] = d11
        Lm[0,1] = d12
        Lm[0,2] = d13
        Lm[0,3] = d14
        Lm[1,0] = d21
        Lm[1,1] = d22
        Lm[1,2] = d23
        Lm[1,3] = d24
        Lm[2,0] = d31
        Lm[2,1] = d32
        Lm[2,2] = d33
        Lm[2,3] = d34    
        Lm[3,0] = d41
        Lm[3,1] = d42
        Lm[3,2] = d43
        Lm[3,3] = d44 
        
    elif len(Lm) == 6:

        e0 = -eps4eps2m #eps_zx/eps_zz
        e1 = -beta*eps2m
        e2 = -eps5eps2m #eps_zy/eps_zz    
        
        Lm[0,0] = 0.
        Lm[0,1] = 0.
        Lm[0,2] = beta
        Lm[0,3] = 0.

        Lm[1,0] = d11
        Lm[1,1] = d12
        Lm[1,2] = d13
        Lm[1,3] = d14
        Lm[2,0] = d21
        Lm[2,1] = d22
        Lm[2,2] = d23
        Lm[2,3] = d24
        Lm[3,0] = d31
        Lm[3,1] = d32
        Lm[3,2] = d33
        Lm[3,3] = d34    
        Lm[4,0] = d41
        Lm[4,1] = d42
        Lm[4,2] = d43
        Lm[4,3] = d44         
    
        Lm[5,0] = e0
        Lm[5,1] = e1
        Lm[5,2] = e2
        Lm[5,3] = 0.        
    
@nb.njit([(NFDTYPE,) + (NCDTYPE,)*36 + (NCDTYPE[:,:],)])          
def _auxiliary_matrix_m(beta,
                        m11,m12,m13,m14,m15,m16,
                        m21,m22,m23,m24,m25,m26,
                        m31,m32,m33,m34,m35,m36,
                        m41,m42,m43,m44,m45,m46,      
                        m51,m52,m53,m54,m55,m56, 
                        m61,m62,m63,m64,m65,m66, 
                        Lm):
    """Berreman's version of the auxiliary matrix computed from elements mij
    of the 6x6 M matrix, where (Dx,Dy,Dz,Bx,By,Bz)^T = M@(Ex,Ey,Ez,Hx,Hy,Hz)^T.
    The upper left quadrant is the dielectric tensor, while the lower right
    quadrantant is the permeability tensor. See [Berreman] for details.
    
    If Lm is set to a shape of 6x4, it also computes the elements of Pz matrix
    That is, (Hz,Ez) = Pz @ (Ex,Hy,Ey,Hx). The first and last row of the auxiliary matrix
    are the first and second row of the Pz matrix. 
    """
    
    d = m33 * m66 - m36 * m63
    
    a31 = (m61 * m36 - m31 * m66)/ d 
    a32 = ((m62-beta) * m36 - m32 * m66)/d 
    a34 = (m64 * m36 - m34 * m66) / d
    a35 = (m65 * m36 - (m35 + beta)* m66) / d
    a61 = (m63 * m31 - m33 * m61)/ d
    a62 = (m63 * m32 - m33 * (m62 - beta)) / d
    a64 = (m63 * m34 - m33 * m64) / d
    a65 = (m63 * (m35 + beta) - m33 * m65) / d
    
    if len(Lm) == 2:
        Lm[0,0] = a61
        Lm[0,1] = a65
        Lm[0,2] = a62
        Lm[0,3] = -a64
        Lm[1,0] = a31
        Lm[1,1] = a35
        Lm[1,2] = a32
        Lm[1,3] = -a34  
        return
    
    d21 = m11 + m13 * a31 + m16 * a61
    d23 = m12 + m13 * a32 + m16 * a62
    d24 = -(m14 + m13 * a34 + m16 * a64)
    d22 = m15 + m13 * a35 + m16 * a65
    d41 = m21 + m23* a31 + (m26 - beta) * a61
    d43 = m22 + m23 * a32 + (m26-beta) * a62
    d44 = -(m24 + m23*a34 + (m26 - beta) * a64)
    d42 = m25 + m23*a35 + (m26 - beta) * a65
    d31 = -(m41 + m43*a31 + m46 * a61)
    d33 = -(m42 + m43 * a32 + m46* a62)
    d34 = m44 + m43*a34 + m46 * a64
    d32 = -(m45 + m43 * a35 + m46 * a65)
    d11 = m51 + (m53 + beta) * a31 + m56 * a61
    d13 = m52 + (m53 + beta) * a32 + m56 * a62
    d14 = -(m54 + (m53 + beta) * a34 + m56 * a64)
    d12 = m55 + (m53 + beta) * a35 + m56 * a65
    
    if len(Lm) == 4:
        Lm[0,0] = d11
        Lm[0,1] = d12
        Lm[0,2] = d13
        Lm[0,3] = -d14
        Lm[1,0] = d21
        Lm[1,1] = d22
        Lm[1,2] = d23
        Lm[1,3] = -d24
        Lm[2,0] = d31
        Lm[2,1] = d32
        Lm[2,2] = d33
        Lm[2,3] = -d34    
        Lm[3,0] = -d41
        Lm[3,1] = -d42
        Lm[3,2] = -d43
        Lm[3,3] = d44 
    else:

        Lm[0,0] = a61
        Lm[0,1] = a65
        Lm[0,2] = a62
        Lm[0,3] = -a64
        
        Lm[1,0] = d11
        Lm[1,1] = d12
        Lm[1,2] = d13
        Lm[1,3] = -d14
        Lm[2,0] = d21
        Lm[2,1] = d22
        Lm[2,2] = d23
        Lm[2,3] = -d24
        Lm[3,0] = d31
        Lm[3,1] = d32
        Lm[3,2] = d33
        Lm[3,3] = -d34    
        Lm[4,0] = -d41
        Lm[4,1] = -d42
        Lm[4,2] = -d43
        Lm[4,3] = d44 
        
        Lm[5,0] = a31
        Lm[5,1] = a35
        Lm[5,2] = a32
        Lm[5,3] = -a34          
   
@nb.njit([(NFDTYPE,NCDTYPE[:],NCDTYPE[:],NCDTYPE[:,:])])                                                                
def _auxiliary_matrix_eps_mu(beta,eps, mu, Lm):
    """A helper function, computes func:`_auxiliary_matrix_m` from a symmetric
    6-component tensors epsilon and mu
    """
    m11 = eps[0] #eps11
    m22 = eps[1] #eps22
    m33 = eps[2] #eps33
    
    if len(eps) == 6:
        m12 = eps[3] #eps12
        m21 = eps[3] #eps is symmetric
        m13 = eps[4] #eps13
        m31 = eps[4] #eps is symmetric
        m23 = eps[5] #eps23
        m32 = eps[5] #eps is symmetric
    else:
        m12 = NCDTYPE(0.)
        m21 = NCDTYPE(0.)
        m13 = NCDTYPE(0.)
        m31 = NCDTYPE(0.)
        m23 = NCDTYPE(0.)
        m32 = NCDTYPE(0.)     
    
     
    m44 = mu[0] #mu11
    m55 = mu[1] #mu22
    m66 = mu[2] #mu33
    if len(mu) == 6:
        m45 = mu[3] #mu12
        m54 = mu[3] #mu is symmetric
        m46 = mu[4] #mu13
        m64 = mu[4] #mu is symmetric
        m56 = mu[5] #mu23
        m65 = mu[5] #mu is symmetric
    else:
        m45 = NCDTYPE(0.)
        m54 = NCDTYPE(0.)
        m46 = NCDTYPE(0.)
        m64 = NCDTYPE(0.)
        m56 = NCDTYPE(0.)
        m65 = NCDTYPE(0.)      
    
    m41 = 0
    m51 = 0
    m61 = 0
    m42 = 0
    m52 = 0
    m62 = 0    
    m43 = 0
    m53 = 0
    m63 = 0  

    m14 = 0
    m15 = 0
    m16 = 0
    m24 = 0
    m25 = 0
    m26 = 0    
    m34 = 0
    m35 = 0
    m36 = 0  
    
    _auxiliary_matrix_m(beta,
                            m11,m12,m13,m14,m15,m16,
                            m21,m22,m23,m24,m25,m26,
                            m31,m32,m33,m34,m35,m36,
                            m41,m42,m43,m44,m45,m46,      
                            m51,m52,m53,m54,m55,m56, 
                            m61,m62,m63,m64,m65,m66, 
                            Lm)
    
@nb.njit([(NFDTYPE,NCDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:])])                                                                
def _auxiliary_matrix_general(beta,eps, mu, rho, rho_prime, Lm):
    """A helper function, computes func:`_auxiliary_matrix_m` from 
    
    epsilon, mu, rho and rho_prime as defined in [Berreman]
    """
    m11 = eps[0,0]
    m22 = eps[1,1]
    m33 = eps[2,2] 
    m12 = eps[0,1]
    m21 = eps[1,0] 
    m13 = eps[0,2] 
    m31 = eps[2,0] 
    m23 = eps[1,2] 
    m32 = eps[2,1] 
    
    m44 = mu[0,0]
    m55 = mu[1,1]
    m66 = mu[2,2]
    m45 = mu[0,1]
    m54 = mu[1,0]
    m46 = mu[0,2]
    m64 = mu[2,0]
    m56 = mu[1,2]
    m65 = mu[2,1]
    
    m41 = rho[0,0]
    m51 = rho[1,0]
    m61 = rho[2,0]
    m42 = rho[0,1]
    m52 = rho[1,1]
    m62 = rho[2,1]    
    m43 = rho[0,2]
    m53 = rho[1,2]
    m63 = rho[2,2]  

    m14 = rho_prime[0,0]
    m15 = rho_prime[0,1]
    m16 = rho_prime[0,2]
    m24 = rho_prime[1,0]
    m25 = rho_prime[1,1]
    m26 = rho_prime[1,2]    
    m34 = rho_prime[2,0]
    m35 = rho_prime[2,1]
    m36 = rho_prime[2,2]  
    
    _auxiliary_matrix_m(beta,
                            m11,m12,m13,m14,m15,m16,
                            m21,m22,m23,m24,m25,m26,
                            m31,m32,m33,m34,m35,m36,
                            m41,m42,m43,m44,m45,m46,      
                            m51,m52,m53,m54,m55,m56, 
                            m61,m62,m63,m64,m65,m66, 
                            Lm)
    

    
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(k),(l),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _auxiliary_matrix_eps_vec(beta,phi,epsilon,angles,dummy,Lm):
    """Vectorized version of the _auxiliary_matrix_eps, for rpropagation in any plane.
    Computes Eq. 57 [Petelin]. See :func:`_auxiliary_matrix_eps` for details
    """
    assert len(epsilon) == 6
    rv = np.empty((2,),beta.dtype)
    eps_rot = np.empty((6,),epsilon.dtype)
    
    rv[0] = np.cos(phi[0])
    rv[1] = np.sin(phi[0])
    
    R = np.empty((3,3),FDTYPE)
    
    _calc_rotations(phi[0],angles,R)
    _rotate_tensor(R,epsilon,eps_rot)    
    _auxiliary_matrix_eps(beta[0],eps_rot,Lm)
    
    if len(dummy) == 6:
        _rotate_field_columns(rv, Lm[1:5], Lm[1:5])
    elif len(dummy) == 4:
        _rotate_field_columns(rv, Lm, Lm)
        
    for i in range(len(dummy)):
        _rotate_field_rows(Lm[i],rv,Lm[i])
        
        
@nb.njit([(NCDTYPE,NCDTYPE,NCDTYPE,NCDTYPE,NCDTYPE,NCDTYPE,NCDTYPE[:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _eigenvalues_biaxial_aux(a,b,c,d,e,g,alpha): 
    """computes eigenvalue alpha and eigenvector field matrix of uniaxial material"""
    #uniaxial case    
    a2 = a*a
    c2 = c*c
    e2 = e*e

    bd = b*d    
    ce = c*e
    ag = a*g
    
    ace = a*ce
    a2g = a*ag
    
    t1 = a2 - bd + g
    #t1 = a2 - bd - g
    t2 = 2*ace + a2g - bd*g - b*e2 - d*c2
    #t2 = 2*ace - a2g + bd*g - b*e2 - d*c2
    t3 = ce + ag
    #t3 = ce - ag
    
    t12 = t1*t1
    
    #t4 = a2*a2 - 2*a2*bd - 12*c2*d + b2*d2 + 12*ac*e - 12*b*e2 + 2*a2*g - 14*bd*g + g2
    #t4 = t12 - 12*c2*d + 12*ac*e - 12*b*e2 - 12*bd*g 
    #t4 = t12 - 12*(c2*d - ac*e + b*e2 + bd*g) 
    t4 = t12 + 12*(t2 - ace - a2g) 
    #t4 = t12 + 12*(t2 - ace + a2g) 
    
    #s = 2 * t1*t1*t1 - 36*a*t1*t3 + 108*t3*t3 + 108*a2*t2 - 72*t1*t2
    s = 2 * t12*t1 - 36*t1*(a*t3 +2*t2) + 108*(t3*t3 + a2*t2)
    
    onethird = 1/3.
    
    #w = (s + (s*s-4*t4*t4*t4)**0.5)**(onethird)
    #s2 = (2**(onethird)*t4/w + w*2**(-onethird))*onethird
    
    shalf = 0.5*s

    sw = (shalf*shalf - t4*t4*t4)**0.5
    wp = (shalf + sw)**(onethird)
    wm = (shalf - sw)**(onethird)
    s2 = (wp + wm) * onethird

    s1 = a2 - 2*t1*onethird
    s3 = 2 * (a2*a - a*t1 + 2*t3)
    s0 = (s1 + s2)**0.5
    
    s1_plus_s1_minus_s2 = 2*s1 - s2    
    s3_div_s0 = s3/s0 
    
    sp = (s1_plus_s1_minus_s2 + s3_div_s0)**0.5
    sm = (s1_plus_s1_minus_s2 - s3_div_s0)**0.5
    
    #print("s",s0,s1,s2,s3,sp,sm)
    ap = -a + s0
    am = -a - s0
    
    alpha[0] = 0.5 * (ap + sm)  
    alpha[1] = 0.5 * (am - sp) 
    alpha[2] = 0.5 * (ap - sm) 
    alpha[3] = 0.5 * (am + sp)   
        

@nb.njit([(NFDTYPE,NCDTYPE[:],NFDTYPE[:,:],NCDTYPE[:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _eigenvalues_uniaxial(beta,eps0,R,alpha): 
    """computes eigenvalue alpha and eigenvector field matrix of uniaxial material"""
    #uniaxial case
    ct = R[2,2]
    st = -R[2,0] 
    st2 = st * st
    ct2 = ct * ct
    cf = R[1,1]

    eps11 = eps0[0]
    
    delta = eps0[2] -  eps11
    if beta == 0. : #same as calculation for beta !=0, except faster... no multiplying with zeros
        ev02 =  eps11 
        evs = sqrt(ev02)
        u = eps11 + delta * ct2
        w = eps11 * (ev02 + delta)
        sq = sqrt(u*w)/u
        evpp = sq
        evpm = -sq
        
    else: #can also be used for beta=0... just slower
        ev02 =  eps11 - beta * beta
        evs = sqrt(ev02)
        
        u = eps11 + delta * ct2
        gama = beta * cf
        v = gama * delta * 2 * st * ct
        w = gama * gama * (delta * st2)- eps11 * (ev02 + delta)
        
        sq = sqrt(v*v-4*u*w)/2/u
        v = v/2/u
        
        evpp = -v + sq
        evpm = -v - sq
        
    # if np.abs(evpp - evs) < ATOL:
    #     evs = (evpp + evs)/2.
    #     evpp = evs
        
    # if np.abs(-evpm + evs) < ATOL:
    #     evs = (-evpm + evs)/2.
    #     evpp = -evs        
        
    alpha[0] = evpp
    alpha[1] = evpm
    alpha[2] = evs
    alpha[3] = -evs 
           
@nb.guvectorize([(NUDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(),(),(),(k),(l),(m,n)->(n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _eigenvalues_aux_vec(case,beta,phi,epsilon,angles,dummy,alpha,Lm):
    """Vectorized version of the _auxiliary_matrix_eps, for rpropagation in any plane.
    Computes Eq. 57 [Petelin]. See :func:`_auxiliary_matrix_eps` for details
    """
    assert len(epsilon) in (3,6)
    
    CASE = case[0]
    
    # auto determine CASE
    if CASE == 0:
        if len(epsilon) == 6 and (epsilon[3] != 0 or epsilon[4] != 0 or epsilon[5] != 0):
            # in case we use 6 component tensor, and at least one offdiagonal is not zero
            # we must treat the sample as a biaxial
            CASE = 4 # biaxial with off-diag epsilon
        elif (epsilon[0] == epsilon[1]):
            if epsilon[1]==epsilon[2]:
                CASE = 1 #isotropic
            else:
                CASE = 2 #uniaxial
        else:
            CASE = 3 #biaxial with diagonal eps
            
    rv = np.empty((2,),beta.dtype)
    eps_rot = np.empty((6,),epsilon.dtype)
    
    rv[0] = np.cos(phi[0])
    rv[1] = np.sin(phi[0])
    
    R = np.empty((3,3),FDTYPE)
    
    
    if CASE in (1,2):
        _calc_rotations_uniaxial(phi[0],angles,R)
        
    else:
        _calc_rotations(phi[0],angles,R) #store rotation matrix in Fi.real[0:3,0:3]

    eps_rot = np.empty((6,), epsilon.dtype)
    if len(epsilon) == 3:
       _rotate_diagonal_tensor(R,epsilon,eps_rot)
    else: #CASE 0, we must rotate full 6-component tensor
        assert len(epsilon) >= 6
        _rotate_tensor(R,epsilon,eps_rot)
        
    _auxiliary_matrix_eps(beta[0],eps_rot,Lm)
    
    if len(dummy) == 6:
        L = Lm[1:5]
    else:
        L = Lm
    
    if CASE in (1,2):
        _eigenvalues_uniaxial(beta[0],epsilon,R,alpha)
    else:
        a = -L[0,0]
        b = L[0,1]
        c = -L[0,2]
        d = L[1,0]
        e = L[1,2]
        g = L[3,2]
        _eigenvalues_biaxial_aux(a,b,c,d,e,g,alpha)
    
    if len(dummy) == 6:
        _rotate_field_columns(rv, Lm[1:5], Lm[1:5])
    elif len(dummy) == 4:
        _rotate_field_columns(rv, Lm, Lm)
        
    for i in range(len(dummy)):
        _rotate_field_rows(Lm[i],rv,Lm[i])
        
@nb.njit([NCDTYPE(NFDTYPE,NCDTYPE,NCDTYPE)], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _isotropic_eigenvalue(beta,eps,mu):  
    epsmu = eps*mu
    aout = sqrt(epsmu-beta**2)
    return aout
        
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(),(),(),(),(m,n)->(n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _isotropic_eigenvalues_aux_vec(beta,phi,eps,mu,dummy,alpha,Lm):

    a = _isotropic_eigenvalue(beta[0],eps[0],mu[0])
    alpha[0] = a
    alpha[1] = -a
    alpha[2] = a
    alpha[3] = -a
    
    rv = np.empty((2,),beta.dtype)
    epsilon = np.empty((3,),eps.dtype)
    epsilon[:] = eps[0]
    
    rv[0] = np.cos(phi[0])
    rv[1] = np.sin(phi[0])
    
    _auxiliary_matrix_eps(beta[0],epsilon,Lm)
    
    if len(dummy) == 6:
        _rotate_field_columns(rv, Lm[1:5], Lm[1:5])
    elif len(dummy) == 4:
        _rotate_field_columns(rv, Lm, Lm)
        
    for i in range(len(dummy)):
        _rotate_field_rows(Lm[i],rv,Lm[i])

@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(k),(k),(l),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _auxiliary_matrix_eps_mu_vec(beta,phi,epsilon,mu,angles,dummy,Lm):
    """Vectorized version of the _auxiliary_matrix_eps_mu, for propagation in any plane.
    See :func:`_auxiliary_matrix_eps_mu` for details.
    """
    assert len(epsilon) == 6
    rv = np.empty((2,),beta.dtype)
    eps_rot = np.empty((6,),epsilon.dtype)
    mu_rot = np.empty((6,),mu.dtype)
    
    rv[0] = np.cos(phi[0])
    rv[1] = np.sin(phi[0])
    
    R = np.empty((3,3),FDTYPE) 
    
    _calc_rotations(phi[0],angles,R)
    _rotate_tensor(R,epsilon,eps_rot)  
    _rotate_tensor(R,mu,mu_rot) 
    _auxiliary_matrix_eps_mu(beta[0],eps_rot,mu_rot,Lm)
    
    if len(dummy) == 6:
        _rotate_field_columns(rv, Lm[1:5], Lm[1:5])
    elif len(dummy) == 4:
        _rotate_field_columns(rv, Lm, Lm)
    for i in range(len(dummy)):
        _rotate_field_rows(Lm[i],rv,Lm[i])

@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(k,k),(k,k),(k,k),(k,k),(l),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _auxiliary_matrix_general_vec(beta,phi,epsilon,mu,rho,rho_prime,angles,dummy,Lm):
    """Vectorized version of the _auxiliary_matrix_general for propagation in any plane.
    See :func:`_auxiliary_matrix_general` for details.
    """
    assert len(epsilon) == 3
    rv = np.empty((2,),beta.dtype)
    eps_rot = np.empty((3,3),epsilon.dtype)
    mu_rot = np.empty((3,3),mu.dtype)
    rho_rot = np.empty((3,3),rho.dtype)
    rho_prime_rot = np.empty((3,3),rho_prime.dtype)
    R = np.empty((3,3),FDTYPE)
    
    rv[0] = np.cos(phi[0])
    rv[1] = np.sin(phi[0])
    
    _calc_rotations(phi[0],angles,R)
    _rotate_matrix(R,epsilon,eps_rot)  
    _rotate_matrix(R,mu,mu_rot) 
    _rotate_matrix(R,rho,rho_prime_rot) 
    _rotate_matrix(R,rho_prime,rho_prime_rot) 
    
    _auxiliary_matrix_general(beta[0],eps_rot,mu_rot,rho_rot,rho_prime_rot,Lm)
    
    if len(dummy) == 6:
        _rotate_field_columns(rv, Lm[1:5], Lm[1:5])
    elif len(dummy) == 4:
        _rotate_field_columns(rv, Lm, Lm)
    for i in range(len(dummy)):
        _rotate_field_rows(Lm[i],rv,Lm[i])
        
@nb.njit([NFDTYPE(NCDTYPE[:])], cache = NUMBA_CACHE)
def _poynting_z_real(field):
    """Computes poynting vector from the field vector"""
    tmp1 = (field[0].real * field[1].real + field[0].imag * field[1].imag)
    tmp2 = (field[2].real * field[3].real + field[2].imag * field[3].imag)
    return (tmp1-tmp2)*POYNTING_NORM 
        
@nb.njit([(NCDTYPE[:,:], NCDTYPE[:,:])])
def _normalize_field_matrix(fmat, out):
    for i in range(4):
        if fmat.shape[0] == 6:
            n = np.abs(_poynting_z_real(fmat[1:-1,i]))**0.5
        else:
            n = np.abs(_poynting_z_real(fmat[:,i]))**0.5
        try:
            n = 1./n
        except:
            n = 0.
        #if n != 0.:
        #    n = 1/n
        #    n = 0.
        #else:
        #    n = 1./n
        out[0,i] = fmat[0,i] * n 
        out[1,i] = fmat[1,i] * n
        out[2,i] = fmat[2,i] * n
        out[3,i] = fmat[3,i] * n
        if fmat.shape[0] == 6:
            out[4,i] = fmat[4,i] * n
            out[5,i] = fmat[5,i] * n    
        
@nb.njit([(NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE)
def _copy_sorted(alpha,fmat, out_alpha, out_fmat):
    """Eigen modes sorting based on the computed poynting vector direction"""
    i = 0
    j = 1

    ok = True
     
    for k in range(4):
        p = _poynting_z_real(fmat[:,k])

        if p >= 0.:
            if i >=4:
                ok = False
            if ok:
                out_alpha[i] = alpha[k]
                out_fmat[:,i] = fmat[:,k]
            i = i + 2
        else:
            if j >=4:
                ok = False
            if ok : 
                out_alpha[j] = alpha[k]
                out_fmat[:,j] = fmat[:,k]
            j = j + 2
            
    if ok == False:
        print("Could not sort eigenvectors! Setting the field matrix eigenvectors to zero, and eigenvalue to np.nan!")
        for i in range(4):
            #indicate that something went wrong, and that sorting was unsucesful
            out_alpha[i] = np.nan
            out_fmat[:,i] = 0
            
@nb.njit([(NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE)
def _copy_sorted2(alpha,fmat, out_alpha, out_fmat):
    """Eigen modes sorting based on the computed poynting vector direction.
    If it cannot determine direction from the poyting vector, it silently
    skips vector ordering. This may happen in case eigenvalues are complex with
    no real part.
    """
    i = 0
    j = 1
    
    for k in range(4):
        p = _poynting_z_real(fmat[:,k])

        if p >= 0.:
            if i > 3:
                i = j
                j = j + 2
            out_alpha[i] = alpha[k]
            out_fmat[:,i] = fmat[:,k]
            i = i + 2
        else:
            if j > 3:
                j = i
                i = i + 2
            out_alpha[j] = alpha[k]
            out_fmat[:,j] = fmat[:,k]
            j = j + 2
            
@nb.njit([(NCDTYPE[:],NCDTYPE[:])], cache = NUMBA_CACHE)
def _copy_eigvals_sorted(alpha,out):
    """Eigen modes sorting based on the computed poynting vector direction.
    If it cannot determine direction from the poyting vector, it silently
    skips vector ordering. This may happen in case eigenvalues are complex with
    no real part.
    """
    i = 0
    j = 1
    
    for k in range(4):
        p = alpha[k].real

        if p >= 0.:
            if i > 3:
                i = j
                j = j + 2
            out[i] = alpha[k]
            i = i + 2
        else:
            if j > 3:
                j = i
                i = i + 2
            out[j] = alpha[k]
            j = j + 2
            
@nb.njit([NFDTYPE(NCDTYPE,NCDTYPE,NCDTYPE)], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)  
def _vec_norm(x,y,z):
    norm = x.real * x.real + y.real * y.real + z.real * z.real
    norm += (x.imag * x.imag + y.imag * y.imag + z.imag * z.imag)
    return sqrt(norm)
    
    
@nb.njit([(NCDTYPE,NCDTYPE,NCDTYPE,NCDTYPE,NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _normalize_fresnel(e0,e1,e2,e3,F): 
    """Normalizes field vector so that norm of the electric field (ex,ey,ez) is 1
    Needs Pz matrix components e0 e1 and e2 to do that.
    """
    for i in range(4):
        ex = F[0,i] 
        hy = F[1,i]
        ey = F[2,i]
        hx = F[3,i]
        ez = e0 * ex + e1 * hy  + e2 * ey + e3 * hx
        norm = _vec_norm(ex,ey,ez)         
        F[0,i] = F[0,i]/norm
        F[1,i] = F[1,i]/norm
        F[2,i] = F[2,i]/norm
        F[3,i] = F[3,i]/norm
            

@nb.guvectorize([(NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(m,n)->(n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)               
def general_eigensystem(aux, alpha, fmat):
    """same as np.linalg.eig. For 4x4 matrix it also performs pynting vector 
    eigenvector sorting. Optionally, normalizes the vectors to unit intensity"""
    assert aux.shape[1] == 4
    assert aux.shape[0] in (4,6)
    
    if len(aux)==6:
        F = fmat[1:5]
        alpha0,F0 = np.linalg.eig(aux[1:5])        
    else:
        F = fmat
        alpha0,F0 = np.linalg.eig(aux)
        
    _copy_sorted2(alpha0,F0, alpha, F)
    
    if len(aux) == 4:    
        #normalize base vectors to unity size
        for j in range(4):
            tmp = 0.
            for i in range(4):
                tmp += F[i,j].real * F[i,j].real + F[i,j].imag * F[i,j].imag
            
            tmp = (tmp) ** 0.5     
            #tmp = _poynting(F[:,j])
            if tmp != 0:
                F[0,j] = F[0,j]/tmp 
                F[1,j] = F[1,j]/tmp 
                F[2,j] = F[2,j]/tmp 
                F[3,j] = F[3,j]/tmp 
            
    if len(aux)==6:
        _normalize_fresnel(aux[5,0],aux[5,1],aux[5,2],aux[5,3],F)
        # perform Pz@F
        _dotmm24(aux[0::5],F,fmat[0::5])
        
_eig_vec = general_eigensystem
     
@nb.guvectorize([(NCDTYPE[:,:],NCDTYPE[:])],
                 "(m,n)->(n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)               
def general_eigenvalues(aux, alpha):
    """same as np.linalg.eig. For 4x4 matrix it also performs pynting vector 
    eigenvector sorting."""
    assert aux.shape[1] == 4
    assert aux.shape[0] in (4,6)
    
    if len(aux)==6:
        alpha0 = np.linalg.eigvals(aux[1:5])        
    else:
        alpha0 = np.linalg.eigvals(aux)
        
    _copy_eigvals_sorted(alpha0,alpha)
    
_eigvals_vec =  general_eigenvalues


          
@nb.njit([NCDTYPE(NFDTYPE,NCDTYPE,NCDTYPE,NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _isotropic_field_matrix_prime(beta,eps,mu,F):
    
    epsmu = eps*mu
    norm = sqrt(epsmu)
    aout = sqrt(epsmu-beta**2)

    s = aout / mu
    p = s/norm
    
    if F.shape[0] == 4:
        F[0,0] = p
        F[0,1] = p
        F[0,2] = 0.
        F[0,3] = 0.
        F[1,0] = norm
        F[1,1] = -norm
        
        F[1,2] = 0.
        F[1,3] = 0.
        F[2,0] = 0.
        F[2,1] = 0.
        F[2,2] = 1
        F[2,3] = 1
        F[3,0] = 0.
        F[3,1] = 0.
        F[3,2] = -s
        F[3,3] = s
    elif F.shape[0] == 6:

        
        F[1,0] = p
        F[1,1] = p
        F[1,2] = 0.
        F[1,3] = 0.
        F[2,0] = norm
        F[2,1] = -norm
        
        F[2,2] = 0.
        F[2,3] = 0.
        F[3,0] = 0.
        F[3,1] = 0.
        F[3,2] = 1
        F[3,3] = 1
        F[4,0] = 0.
        F[4,1] = 0.
        F[4,2] = -s
        F[4,3] = s  
        
        # computes Hz part of Pz.F
        beta_mu = beta/mu
        F[0,0] = beta_mu * F[3,0]
        F[0,1] = beta_mu * F[3,1]
        F[0,2] = beta_mu * F[3,2]
        F[0,3] = beta_mu * F[3,3]
        
        # computes Ez part of Pz.F
        beta_eps = -beta/eps
        F[5,0] = beta_eps * F[2,0]
        F[5,1] = beta_eps * F[2,1]
        F[5,2] = beta_eps * F[2,2]
        F[5,3] = beta_eps * F[2,3] 
        
    return aout
        
@nb.njit([(NFDTYPE,NCDTYPE,NCDTYPE,NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _isotropic_eigensystem_prime(beta,eps,mu,alpha,F):
    """computes eigenvalue alpha and eigenvector field matrix of isotropic material"""
    aout = _isotropic_field_matrix_prime(beta,eps,mu,F)
    
    alpha[0] = aout
    alpha[1] = -aout
    alpha[2] = aout
    alpha[3] = -aout 
     
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(),(),(j),(),(),(m,n)->(n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _isotropic_eigensystem_vec(beta,phi,rv,eps,mu,dummy,alpha,out):
    # compute alpha,F'
    _isotropic_eigensystem_prime(beta[0],eps[0],mu[0],alpha,out)
    if dummy.shape[0] == 6:    
        F = out[1:5]
    else:
        F = out
    # compute R'.F'
    _dotr2m(rv,F,F)
    
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:])],
                 "(),(),(),(),(m,n)->(n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _isotropic_eigenvalues_vec(beta,phi,eps,mu,dummy,alpha):
    a = _isotropic_eigenvalue(beta[0],eps[0],mu[0])
    alpha[0] = a
    alpha[1] = -a
    alpha[2] = a
    alpha[3] = -a
    
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(j),(),(),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _beam_matrix_vec(beta,phi,rv,eps,mu,dummy,out):
    # compute alpha,F'
    _isotropic_field_matrix_prime(beta[0],eps[0],mu[0],out)
    
    if dummy.shape[0] == 6:    
        F = out[1:5]
    else:
        F = out
        
    # compute F'.RT
    _dotjr2(F,rv,F)
    # compute R'.F'.RT
    _dotr2m(rv,F,F)
    # normalize intensity
    _normalize_field_matrix(out,out)
          
@nb.njit([(NFDTYPE,NCDTYPE,NCDTYPE,NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _alphaf_eps_mu_iso(beta,eps,mu,alpha,F):
    """computes eigenvalue alpha and eigenvector field matrix of isotropic material"""
    
    epsmu = eps*mu
    norm = sqrt(epsmu)
    aout = sqrt(epsmu-beta**2)
    
    alpha[0] = aout
    alpha[1] = -aout
    alpha[2] = aout
    alpha[3] = -aout 
    
    s = aout / mu
    p = s/norm

    F[0,0] = p
    F[0,1] = p
    F[0,2] = 0.
    F[0,3] = 0.
    F[1,0] = norm
    F[1,1] = -norm
    
    F[1,2] = 0.
    F[1,3] = 0.
    F[2,0] = 0.
    F[2,1] = 0.
    F[2,2] = 1
    F[2,3] = 1
    F[3,0] = 0.
    F[3,1] = 0.
    F[3,2] = -s
    F[3,3] = s
    
@nb.njit([(NFDTYPE,NCDTYPE,NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _alphaf_eps_iso(beta,eps,alpha,F):
    """computes eigenvalue alpha and eigenvector field matrix of isotropic material"""  
    _alphaf_eps_mu_iso(beta,eps,1.,alpha,F)

    
    
# @nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
#                  "(),(),(l),(),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
# def _b_vec(beta,phi,rv,eps,dummy,F):
#     if dummy.shape[0] == 6:
#         FULL_MATRIX = True # output a 6x4 matrix
#     else:
#         FULL_MATRIX = False 

#     _f_iso(beta[0],eps[0],F)
    
#     if FULL_MATRIX:
#         e0 = 0. #eps_zx/eps_zz
#         e1 = -beta[0]/eps[0] #beta/eps_zz
#         e2 = 0. #eps_zy/eps_zz
    
#     # performs F = F@R^T
#     _dotjr2(F,rv,F)

#     if FULL_MATRIX:
        
#         F00 = beta[0]*F[2,0]
#         F01 = beta[0]*F[2,1]
#         F02 = beta[0]*F[2,2]
#         F03 = beta[0]*F[2,3]
#         F50 = e0 * F[0,0] + e1 * F[1,0] + e2 * F[2,0]
#         F51 = e0 * F[0,1] + e1 * F[1,1] + e2 * F[2,1]
#         F52 = e0 * F[0,2] + e1 * F[1,2] + e2 * F[2,2]
#         F53 = e0 * F[0,3] + e1 * F[1,3] + e2 * F[2,3]
    
#     # performs F = R'@F
#     _dotr2m(rv,F,F)
    
#     if FULL_MATRIX:
#         #reorder and fill
#         F[5,0] = F50
#         F[5,1] = F51
#         F[5,2] = F52
#         F[5,3] = F53
        
#         F[4] = F[3]
#         F[3] = F[2]
#         F[2] = F[1]
#         F[1] = F[0]
            
#         F[0,0] = F00
#         F[0,1] = F01
#         F[0,2] = F02
#         F[0,3] = F03  
    

    
@nb.njit([(NFDTYPE,NCDTYPE[:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _eigenvectors_biaxial(beta,eps,alpha,out): 
    #uniaxial case
    eps11 = eps[0]
    eps22 = eps[1]
    eps33 = eps[2]
    eps12 = eps[3]
    eps13 = eps[4]
    eps23 = eps[5]
    
    _eps33 = 1./eps33
    
    beta2 = beta*beta
    
    _eps13 = eps13 * _eps33
    _eps23 = eps23 * _eps33
    
    e = eps12 - _eps13 * eps23 
    g = beta2 - eps22 + _eps23 * eps23
        
    a = beta * _eps13
    b = 1 - beta2 * _eps33
    c = beta * _eps23 
    d = eps11 - _eps13 * eps13 
    
    ac_minus_be = a*c - b*e
    cd_minus_ae = c*d - a*e
    bd_minus_a2 = b*d - a*a
    bg_plus_c2 = b*g + c*c
    ce_plus_ag = c*e + a*g
    
    eig1 = alpha[0]
    eig2 = alpha[2]
    
        
    if np.abs(g + eig1**2) < ATOL and np.abs(b*d - (eig2 + a)**2) < ATOL: 
        out[0,0] = 1
        out[1,0] = (eig2+a)/b
        out[2,0] = 0
        out[3,0] = 0    
        out[0,2] = 0
        out[1,2] = 0
        out[2,2] = 1
        out[3,2] = -eig1
        
    elif np.abs(g + eig2**2) < ATOL and np.abs(b*d - (eig1 + a)**2) < ATOL: 
        out[0,0] = 1
        out[1,0] = (eig1+a)/b
        out[2,0] = 0
        out[3,0] = 0    
        out[0,2] = 0
        out[1,2] = 0
        out[2,2] = 1
        out[3,2] = -eig2        
    else:
        
        eig = alpha[0]
        eig2 = eig*eig
        out[0,0] = (bg_plus_c2 + b*eig2)
        out[1,0] = (ce_plus_ag + g*eig + a*eig2 + eig2*eig)
        out[2,0] = -ac_minus_be - c *eig
        out[3,0] = -out[2,0]*eig
        
        eig = alpha[2]
    
        out[0,2] = (ac_minus_be + c*eig)
        out[1,2] = (cd_minus_ae - e*eig)
        out[2,2] = bd_minus_a2 - 2*a*eig - eig*eig
        out[3,2] = -out[2,2]*eig


    eig1 = alpha[1]
    eig2 = alpha[3]
    
        
    if np.abs(g + eig1**2) < ATOL and np.abs(b*d - (eig2 + a)**2) < ATOL: 
        out[0,1] = 1
        out[1,1] = (eig2+a)/b
        out[2,1] = 0
        out[3,1] = 0    
        out[0,3] = 0
        out[1,3] = 0
        out[2,3] = 1
        out[3,3] = -eig1
        
    elif np.abs(g + eig2**2) < ATOL and np.abs(b*d - (eig1 + a)**2) < ATOL: 
        out[0,1] = 1
        out[1,1] = (eig1+a)/b
        out[2,1] = 0
        out[3,1] = 0    
        out[0,3] = 0
        out[1,3] = 0
        out[2,3] = 1
        out[3,3] = -eig2        
    else:
        
        eig = alpha[1]
        eig2 = eig*eig
        out[0,1] = (bg_plus_c2 + b*eig2)
        out[1,1] = (ce_plus_ag + g*eig + a*eig2 + eig2*eig)
        out[2,1] = -ac_minus_be - c *eig
        out[3,1] = -out[2,1]*eig
        
        eig = alpha[3]
    
        out[0,3] = (ac_minus_be + c*eig)
        out[1,3] = (cd_minus_ae - e*eig)
        out[2,3] = bd_minus_a2 - 2*a*eig - eig*eig
        out[3,3] = -out[2,3]*eig        
        
        
    # else:
    #     #degenerate case , simply set the p and s states
    #     n2 = beta2 + alpha[0]**2
    #     ct = np.sqrt(1-beta**2/n2)
    #     n = n2**0.5
    #     out[0,0] = ct
    #     out[1,0] = n
    #     out[2,0] = 0
    #     out[3,0] = 0
        
    #     out[0,2] = 0
    #     out[1,2] = 0
    #     out[2,2] = 1
    #     out[3,2] = -ct*n        
        
    # if np.abs(alpha[1] - alpha[3]) > ATOL:
    #     eig = alpha[1]
    #     eig2 = eig*eig
        
    #     out[0,1] = bg_plus_c2 + b*eig2
    #     out[1,1] = ce_plus_ag + g*eig + a*eig2 + eig2*eig
    #     out[2,1] = -ac_minus_be - c *eig
    #     out[3,1] = -out[2,1]*eig    
        
    
    #     eig = alpha[3]
    
    #     out[0,3] = ac_minus_be + c*eig
    #     out[1,3] = cd_minus_ae - e*eig
    #     out[2,3] = bd_minus_a2-2*a*eig - eig*eig
    #     out[3,3] = -out[2,3]*eig
        
    # else:
        
    #     n2 = beta2 + alpha[1]**2
    #     ct = np.sqrt(1-beta**2/n2)
    #     n = n2**0.5

    #     out[0,1] = ct
    #     out[1,1] = -n
    #     out[2,1] = 0
    #     out[3,1] = 0 

    #     out[0,3] = 0
    #     out[1,3] = 0
    #     out[2,3] = 1
    #     out[3,3] = ct*n 
        
     
  
@nb.njit([(NFDTYPE,NCDTYPE[:],NCDTYPE[:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _eigenvalues_biaxial(beta,eps,alpha): 
    """computes eigenvalue alpha and eigenvector field matrix of uniaxial material"""
    #uniaxial case
    eps11 = eps[0]
    eps22 = eps[1]
    eps33 = eps[2]
    if len(eps) == 6:
        eps12 = eps[3]
        eps13 = eps[4]
        eps23 = eps[5]
    else:
        eps12 = 0
        eps13 = 0
        eps23 = 0
    
    _eps33 = 1./eps33
    
    beta2 = beta*beta
    
    _eps13 = eps13 * _eps33
    _eps23 = eps23 * _eps33
    
    a = beta * _eps13
    b = 1 - beta2 * _eps33
    c = beta * _eps23 
    d = eps11 - _eps13 * eps13 
    e = eps12 - _eps13 * eps23 
    g = -(eps22  -beta2 - _eps23 * eps23)
    
    _eigenvalues_biaxial_aux(a,b,c,d,e,g,alpha)
    


    
@nb.njit([(NFDTYPE,NCDTYPE[:],NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _eigenvectors_uniaxial(beta,eps0,R,alpha,F): 
    """computes eigenvalue alpha and eigenvector field matrix of uniaxial material"""
    #uniaxial case
    ct = R[2,2]
    st = -R[2,0] 
    
    sf = -R[0,1]
    cf = R[1,1]

    eps11 = eps0[0]
    ev02 =  eps11 - beta * beta
    
    evpp = alpha[0] 
    evpm = alpha[1]
    evs = alpha[2]
    
    if beta == 0.:
        # we must hanlde the beta = 0 case because in case st = 0, we get invalid
        # eigenvectors.
        if st == 0.: 
            # this is the only combination that yields degenerate case for any
            # phi angle. Therefore, in order to preserve proper eigenvalue sorting
            # we must enforce the phi = 0 here, so sf=0 and cf=1 to return the
            # solution bound to the eigenframe of the material.
            sf = 0.
            cf = 1.
        
        # compared to beta !=0 case, we do not have dependence on st here.
        # the eigenvectors are only a function of the phi angle.
        
        eps11sf = eps11 * sf
        evssf = evs*sf
        evscf = evs*cf
        eps11cf = eps11*cf

        F[0,2] = -evssf
        F[1,2] = -eps11sf
        F[2,2] = evscf
        F[3,2] = -eps11cf
        
        F[0,3] = -evssf
        F[1,3] = eps11sf 
        F[2,3] = evscf 
        F[3,3] = eps11cf
        
        F[0,0] = cf
        F[1,0] = evpp *cf
        F[2,0] = sf
        F[3,0] = -evpp *sf 
        
        F[0,1] = cf
        F[1,1] = evpm *cf
        F[2,1] = sf
        F[3,1] = -evpm *sf    
        
    else:
        # general case
        sfst = (R[1,2])
        cfst = (R[0,2])                   
                                    
        ctbeta = ct * beta
        ctbetaeps11 = ctbeta / eps11
        eps11sfst = eps11 * sfst
        evssfst = evs*sfst
        evscfst = evs*cfst
        evsctbeta = evs*ctbeta
        ev02cfst = ev02*cfst
        ev02cfsteps11 = ev02cfst/eps11

        F[0,2] = evssfst 
        F[1,2] = eps11sfst
        F[2,2] = ctbeta - evscfst
        F[3,2] = ev02cfst - evsctbeta    

        F[0,3] = -evssfst
        F[1,3] = eps11sfst
        F[2,3] = evscfst + ctbeta
        F[3,3] = ev02cfst + evsctbeta
        
        F[0,0] = evpp*ctbetaeps11 - ev02cfsteps11
        F[1,0] = ctbeta - evpp *cfst 
        F[2,0] = -sfst
        F[3,0] = evpp *sfst
        
        F[0,1] = -evpm*ctbetaeps11 + ev02cfsteps11
        F[1,1] = evpm *cfst - ctbeta
        F[2,1] = sfst
        F[3,1] = -evpm *sfst 
 
        
@nb.njit([(NFDTYPE,NCDTYPE[:],NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _eigenvectors_uniaxial(beta,eps0,R,alpha,F): 
    """computes eigenvalue alpha and eigenvector field matrix of uniaxial material"""
    #uniaxial case
    ct = R[2,2]
    st = -R[2,0] 

    sf = -R[0,1]
    cf = R[1,1]
    
    eps11 = eps0[0]
    ev02 =  eps11 - beta * beta
    
    evpp = alpha[0] 
    evpm = alpha[1]
    evs = alpha[2]
    
    # general case
    sfst = (R[1,2])
    cfst = (R[0,2])                   
                                
    ctbeta = ct * beta
    ctbetaeps11 = ctbeta / eps11
    eps11sfst = eps11 * sfst
    evssfst = evs*sfst
    evscfst = evs*cfst
    evsctbeta = evs*ctbeta
    ev02cfst = ev02*cfst
    ev02cfsteps11 = ev02cfst/eps11
    
    if np.abs(alpha[0] - alpha[2]) > ATOL:
    
        F[0,0] = evpp*ctbetaeps11 - ev02cfsteps11
        F[1,0] = ctbeta - evpp *cfst 
        F[2,0] = -sfst
        F[3,0] = evpp *sfst
        
        F[0,2] = evssfst 
        F[1,2] = eps11sfst
        F[2,2] = ctbeta - evscfst
        F[3,2] = ev02cfst - evsctbeta    

    else:
        n = np.sqrt(eps11)
        #degenerate case 
        F[0,0] = ct
        F[1,0] = n
        F[2,0] = 0
        F[3,0] = 0
        
        F[0,2] = 0
        F[1,2] = 0
        F[2,2] = cf
        F[3,2] = -ct*n  
        
    if np.abs(alpha[1] - alpha[3]) > ATOL:
    
     
        F[0,1] = -evpm*ctbetaeps11 + ev02cfsteps11
        F[1,1] = evpm *cfst - ctbeta
        F[2,1] = sfst
        F[3,1] = -evpm *sfst 

        F[0,3] = -evssfst
        F[1,3] = eps11sfst
        F[2,3] = evscfst + ctbeta
        F[3,3] = ev02cfst + evsctbeta
         
    else:
        F[0,1] = ct
        F[1,1] = -n
        F[2,1] = 0
        F[3,1] = 0 

        F[0,3] = 0
        F[1,3] = 0
        F[2,3] = 1
        F[3,3] = ct*n     
        
@nb.njit([(NCDTYPE[:,:],NUDTYPE)],
                  cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _move_pivot_col(A,col):
    first_col = A[:,0].copy()
    A[:,0] = A[:,col]
    A[:,col] = first_col
    
@nb.njit([(NCDTYPE[:,:],NUDTYPE)],
                  cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)    
def _move_pivot_row(A,row):
    first_row = A[0].copy()
    A[0] = A[row]
    A[row] = first_row      

@nb.njit([(NCDTYPE[:,:],)],
                  cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)  
def _reduce_rows_top(A):
    for i in range(len(A)-1):
        A[i] = A[i] - A[i,0]/A[-1,0]*A[-1]

@nb.njit([(NCDTYPE[:,:],)],
                  cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)         
def _reduce_rows_bottom(A):
    for i in range(1,len(A)):
        A[i] = A[i] - A[i,0]/A[0,0]*A[0]
    
@nb.njit([(NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                  cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH) 
def _eigenvectors(alpha,aux, out):
    
    assert aux.shape[1] == 4
    assert aux.shape[0] in (4,6)
    
    if len(aux)==6:
        L = aux[1:5].copy()
        F = out[1:5]
    else:
        L = aux.copy()
        F = out
        
        
    for i in (0,1,2,3):
        if not i in (2,3) or np.abs(alpha[i-2] - alpha[i]) >= ATOL:
            a = alpha[i]
            A = L - np.eye(4)*a
            p = [0,1,2,3]
          
            
            imax = np.argmax(np.abs(A))
            col = imax % A.shape[1]
            row = imax // A.shape[0]
            
            _move_pivot_col(A,col)
            _move_pivot_row(A,row)
            
            p[0] = col
            p[col] = 0

            _reduce_rows_bottom(A)
            
            T = A[1:,1:]
            
            imax = np.argmax(np.abs(T))
            col = imax % T.shape[1]
            row = imax // T.shape[0]
            
            _move_pivot_col(A[:,1:],col)
            _move_pivot_row(A[1:],row)    
                    
            old = p[1]
            p[1] = p[col+1]
            p[col+1] = old
            
            _reduce_rows_bottom(A[1:,1:])
            _reduce_rows_top(A[0:2,1:])
            
            T = A[2:,2:]
            
            imax = np.argmax(np.abs(T))
            col = imax % T.shape[1]
            row = imax // T.shape[0]
            
            _move_pivot_col(A[:,2:],col)
            _move_pivot_row(A[2:],row)  
             
            old = p[2]
            p[2] = p[col+2]
            p[col+2] = old    
            
            _reduce_rows_bottom(A[2:,2:])
            
            if np.abs(alpha[i%2] - alpha[(i)%2+2]) >= ATOL:
                _reduce_rows_top(A[0:3,2:])
                    
                F[p[0],i] = -A[0,-1]/A[0,0]
                F[p[1],i] = -A[1,-1]/A[1,1]
                F[p[2],i] = -A[2,-1]/A[2,2]
                F[p[3],i] = 1
            else:
                F[p[0],i] = -A[0,-2]/A[0,0]
                F[p[1],i] = -A[1,-2]/A[1,1]
                F[p[2],i] = 1
                F[p[3],i] = 0                  
            
            
        if i in (0,1):
            if np.abs(alpha[i] - alpha[i+2]) < ATOL:
                F[p[0],i+2] = -A[0,-1]/A[0,0]
                F[p[1],i+2] = -A[1,-1]/A[1,1]
                F[p[2],i+2] = 0
                F[p[3],i+2] = 1  
                
    if len(aux)==6:
        _normalize_fresnel(aux[5,0],aux[5,1],aux[5,2],aux[5,3],F)
        # perform Pz@F
        _dotmm24(aux[0::5],F,out[0::5])
        
        
@nb.njit([(NCDTYPE[:,:],NCDTYPE[:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _nonmagnetic_eigenvalues(aux, alpha): 
    """Computes eigenvalue alpha from auxiliary matrix assuming non-magnetic form 
    of the auxiliary matrix. """
    
    # These are all non-zero elements
    
    a = -aux[0,0]
    b = aux[0,1]
    c = -aux[0,2] 
    d = aux[1,0]  
    e = aux[1,2]
    f = -aux[2,3]    #should be -1
    g = aux[3,2]
    
    # The rest are all zero and f should be one, make sure this is the case
    assert f == 1. and aux[0,3] == 0. and aux[1,3] == 0. and aux[3,3] == 0.
    assert aux[2,0] == 0. and aux[2,1] == 0. and aux[2,2] == 0.
    
    _eigenvalues_biaxial_aux(a,b,c,d,e,g,alpha)

@nb.guvectorize([(NCDTYPE[:,:],NCDTYPE[:])],
                 "(m,n)->(n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)               
def nonmagnetic_eigenvalues(aux, alpha):

    assert aux.shape[1] == 4
    assert aux.shape[0] in (4,6)
    
    if len(aux)==6:
        _nonmagnetic_eigenvalues(aux[1:5], alpha)       
    else:
        _nonmagnetic_eigenvalues(aux, alpha) 
          
@nb.guvectorize([(NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(m,n)->(n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)               
def nonmagnetic_eigensystem(aux, alpha, fmat):

    assert aux.shape[1] == 4
    assert aux.shape[0] in (4,6)
    
    if len(aux)==6:
        L = aux[1:5]
        F = fmat[1:5]
    else:
        L = aux
        F = fmat
    _nonmagnetic_eigenvalues(L, alpha)  
    _eigenvectors(alpha,L,F)
    
    if len(aux)==6:
        _normalize_fresnel(aux[5,0],aux[5,1],aux[5,2],aux[5,3],F)
        # perform Pz@F
        _dotmm24(aux[0::5],F,fmat[0::5])

@nb.njit([(NFDTYPE,NCDTYPE[:],NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _alphaf_uniaxial(beta,eps0,R,alpha,F): 
    _eigenvalues_uniaxial(beta,eps0,R,alpha)
    _eigenvectors_uniaxial(beta,eps0,R,alpha,F)
    
@nb.njit([(NFDTYPE,NCDTYPE[:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _alphaf_biaxial(beta,eps,alpha,F): 
    _eigenvalues_biaxial(beta,eps,alpha)
    _eigenvectors_biaxial(beta,eps,alpha,F)
    
# @nb.njit([(NFDTYPE,NCDTYPE[:],NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
# def _alphaf_uniaxial_old(beta,eps0,R,alpha,F): 
#     """computes eigenvalue alpha and eigenvector field matrix of uniaxial material"""
#     #uniaxial case
#     ct = R[2,2]
#     st = -R[2,0] 
#     st2 = st * st
#     ct2 = ct * ct
    
#     sf = -R[0,1]
#     cf = R[1,1]

#     eps11 = eps0[0]
    
   
#     delta = eps0[2] -  eps11
#     if beta == 0. : #same as calculation for beta !=0, except faster... no multiplying with zeros
#         ev02 =  eps11 
#         evs = sqrt(ev02)
#         u = eps11 + delta * ct2
#         w = eps11 * (ev02 + delta)
#         sq = sqrt(u*w)/u
#         evpp = sq
#         evpm = -sq
        
#     else: #can also be used for beta=0... just slower
#         ev02 =  eps11 - beta * beta
#         evs = sqrt(ev02)
        
#         u = eps11 + delta * ct2
#         gama = beta * cf
#         v = gama * delta * 2 * st * ct
#         w = gama * gama * (delta * st2)- eps11 * (ev02 + delta)
        
#         sq = sqrt(v*v-4*u*w)/2/u
#         v = v/2/u
        
#         evpp = -v + sq
#         evpm = -v - sq
        

#     alpha[0] = evpp
#     alpha[1] = evpm
#     alpha[2] = evs
#     alpha[3] = -evs    
    
#     if beta == 0.:
#         # we must hanlde the beta = 0 case because in case st = 0, we get invalid
#         # eigenvectors.
#         if st == 0.: 
#             # this is the only combination that yields degenerate case for any
#             # phi angle. Therefore, in order to preserve proper eigenvalue sorting
#             # we must enforce the phi = 0 here, so sf=0 and cf=1 to return the
#             # solution bound to the eigenframe of the material.
#             sf = 0.
#             cf = 1.
        
#         # compared to beta !=0 case, we do not have dependence on st here.
#         # the eigenvectors are only a function of the phi angle.
        
#         eps11sf = eps11 * sf
#         evssf = evs*sf
#         evscf = evs*cf
#         eps11cf = eps11*cf

#         F[0,2] = -evssf
#         F[1,2] = -eps11sf
#         F[2,2] = evscf
#         F[3,2] = -eps11cf
        
#         F[0,3] = -evssf
#         F[1,3] = eps11sf 
#         F[2,3] = evscf 
#         F[3,3] = eps11cf
        
#         F[0,0] = cf
#         F[1,0] = evpp *cf
#         F[2,0] = sf
#         F[3,0] = -evpp *sf 
        
#         F[0,1] = cf
#         F[1,1] = evpm *cf
#         F[2,1] = sf
#         F[3,1] = -evpm *sf    
        
#     else:
#         # general case
#         sfst = (R[1,2])
#         cfst = (R[0,2])                   
                                    
#         ctbeta = ct * beta
#         ctbetaeps11 = ctbeta / eps11
#         eps11sfst = eps11 * sfst
#         evssfst = evs*sfst
#         evscfst = evs*cfst
#         evsctbeta = evs*ctbeta
#         ev02cfst = ev02*cfst
#         ev02cfsteps11 = ev02cfst/eps11

#         F[0,2] = evssfst 
#         F[1,2] = eps11sfst
#         F[2,2] = ctbeta - evscfst
#         F[3,2] = ev02cfst - evsctbeta    

#         F[0,3] = -evssfst
#         F[1,3] = eps11sfst
#         F[2,3] = evscfst + ctbeta
#         F[3,3] = ev02cfst + evsctbeta
        
#         F[0,0] = evpp*ctbetaeps11 - ev02cfsteps11
#         F[1,0] = ctbeta - evpp *cfst 
#         F[2,0] = -sfst
#         F[3,0] = evpp *sfst
        
#         F[0,1] = -evpm*ctbetaeps11 + ev02cfsteps11
#         F[1,1] = evpm *cfst - ctbeta
#         F[2,1] = sfst
#         F[3,1] = -evpm *sfst 
        
#     # #normalize base vectors
#     # for j in range(4):
#     #     tmp = 0.
#     #     for i in range(4):
#     #         tmp += F[i,j].real * F[i,j].real + F[i,j].imag * F[i,j].imag
        
#     #     tmp = (tmp) ** 0.5
        
#     #     #tmp = _poynting(F[:,j])
#     #     if tmp != 0:
#     #         F[0,j] = F[0,j]/tmp 
#     #         F[1,j] = F[1,j]/tmp 
#     #         F[2,j] = F[2,j]/tmp 
#     #         F[3,j] = F[3,j]/tmp 

 
@nb.njit([(NUDTYPE,NFDTYPE,NFDTYPE,NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                  cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _epsilon_eigensystem(case,beta,phi,epsv,epsa,dummy,alpha,out):
    """eigenvalue solver. Depending on the material parameter
    we choose isotropic, uniaxial  or a biaxial solver.
    
    Becaue the auxiliary matrix is written in the rotated frame (in the plane of incidence with phi = 0)
    We need to rotate the computed vectors using _dotr2m 
    """
    rv = np.empty((2,),FDTYPE)
    
    rv[0] = np.cos(phi)
    rv[1] = np.sin(phi)
    
    assert (case == 5 and len(epsv) != 6) or (case < 5 and case >= 0)
    
    if dummy.shape[0] == 6:
        FULL_MATRIX = True # output a 6x4 matrix
        F = out[1:5]
    else:
        FULL_MATRIX = False # output a 4x4 matrix
        F = out

    CASE = case
    
    # auto determine CASE
    if CASE == 0:
        if len(epsv) == 6 and (epsv[3] != 0 or epsv[4] != 0 or epsv[5] != 0):
            # in case we use 6 component tensor, and at least one offdiagonal is not zero
            # we must treat the sample as a biaxial
            CASE = 4 # biaxial with off-diag epsilon
        elif (epsv[0] == epsv[1]):
            if epsv[1]==epsv[2]:
                CASE = 1 #isotropic
            else:
                CASE = 2 #uniaxial
        else:
            CASE = 3 #biaxial with diagonal eps
        
    #F is a 6x4 matrix... we can use 3x3 part for Rotation matrix and F[:,3] for eps temporary data      

    #R = F.real[0:3,0:3] #reuse array
    R = np.empty((3,3),FDTYPE)

    #isotropic case
    if CASE in (1,5):
        eps =  (epsv[0] + epsv[1] + epsv[2])/3.
        #if FULL_MATRIX:
        e0 = 0. #eps_zx/eps_zz
        e1 = -beta/epsv[2] #beta/eps_zz
        e2 = 0. #eps_zy/eps_zz
        
        
        if CASE == 5:
            _alphaf_eps_iso(beta,eps,alpha,F)
            #no need to normalize... the eigenvectors are already nirmalized
            _normalize_field_matrix(F,F)
        else:
            _alphaf_eps_iso(beta,eps,alpha,F)
            #no need to normalize... the eigenvectors are already nirmalized
            #_normalize_fresnel(beta[0],e0,e1,e2,F)
    #uniaxial
    elif CASE == 2:
        _calc_rotations_uniaxial(phi,epsa,R) #store rotation matrix in Fi.real[0:3,0:3]
        eps = np.empty((6,), epsv.dtype)
        _rotate_diagonal_tensor(R,epsv,eps)
        e0 = -eps[4]/eps[2] #eps_zx/eps_zz
        e1 = -beta/eps[2] #beta/eps_zz
        e2 = -eps[5]/eps[2] #eps_zy/eps_zz
        _alphaf_uniaxial(beta,epsv,R,alpha,F)
        _normalize_fresnel(e0,e1,e2,0.,F)
        
    else:#biaxial case or 6-component
        _calc_rotations(phi,epsa,R) #store rotation matrix in Fi.real[0:3,0:3]

        eps = np.empty((6,), epsv.dtype)
        
        if CASE == 3:
            _rotate_diagonal_tensor(R,epsv,eps)
        else: #CASE 0, we must rotate full 6-component tensor
            assert len(epsv) >= 6
            _rotate_tensor(R,epsv,eps)
        #if FULL_MATRIX:
        e0 = -eps[4]/eps[2] #eps_zx/eps_zz
        e1 = -beta/eps[2] #beta/eps_zz
        e2 = -eps[5]/eps[2] #eps_zy/eps_zz
        
        #_alphaf_biaxial(beta,eps,alpha,F)
        
        _auxiliary_matrix_eps(beta,eps,F) #calculate Lm matrix and put it to F
        _nonmagnetic_eigenvalues(F,alpha)
        #_eigenvectors(alpha,F,F)
        #alpha0,F0 = np.linalg.eig(F)
        #_copy_sorted2(alpha0,F0,alpha,F)#copy data and sort it
        _eigenvectors(alpha,F,F)
        _normalize_fresnel(e0,e1,e2,0.,F)
        
    if CASE == 5:
        _dotjr2(F,rv,F)
        
    if FULL_MATRIX:
        
        F00 = beta*F[2,0]
        F01 = beta*F[2,1]
        F02 = beta*F[2,2]
        F03 = beta*F[2,3]
        
        F50 = e0 * F[0,0] + e1 * F[1,0] + e2 * F[2,0]
        F51 = e0 * F[0,1] + e1 * F[1,1] + e2 * F[2,1]
        F52 = e0 * F[0,2] + e1 * F[1,2] + e2 * F[2,2]
        F53 = e0 * F[0,3] + e1 * F[1,3] + e2 * F[2,3]
        
        out[5,0] = F50
        out[5,1] = F51
        out[5,2] = F52
        out[5,3] = F53
            
        out[0,0] = F00
        out[0,1] = F01
        out[0,2] = F02
        out[0,3] = F03
        
    _dotr2m(rv,F,F)
   

@nb.guvectorize([(NUDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(),(),(),(k),(l),(m,n)->(n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _epsilon_eigensystem_vec(case,beta,phi,epsv,epsa,dummy,alpha,out):
    """eigenvalue solver. Depending on the material parameter
    we choose isotropic, uniaxial  or a biaxial solver.
    
    Becaue the auxiliary matrix is written in the rotated frame (in the plane of incidence with phi = 0)
    We need to rotate the computed vectors using _dotr2m 
    """
    _epsilon_eigensystem(case[0],beta[0],phi[0],epsv,epsa,dummy,alpha,out)
    
@nb.guvectorize([(NUDTYPE[:],NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(),(),(k),(l),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _epsilon_transfer_matrix_vec(case,kd,beta,phi,epsv,epsa,dummy,out):
    alpha = np.empty((4,),out.dtype)
    
    _epsilon_eigensystem(case[0],beta[0],phi[0],epsv,epsa,dummy,alpha,out)
    
    if dummy.shape[0] == 6:
        F = out[1:5]
    else:
        F = out
    Fi = np.empty_like(F)

    alpha[0] =  np.exp((1j*kd[0])*alpha[0])
    alpha[1] =  np.exp((1j*kd[0])*alpha[1])
    alpha[2] =  np.exp((1j*kd[0])*alpha[2])
    alpha[3] =  np.exp((1j*kd[0])*alpha[3])
    
    _dotmd(out,alpha,out)
    _inv4x4(F,Fi)
    
    if len(out) == 6:
        _dotmm64(out,Fi,out)
    else:
        _dotmm4(out,Fi,out)
        
@nb.guvectorize([(NUDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:])],
                 "(),(),(),(k),(l),(m,n)->(n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _field_eigenvalues_vec(case,beta,phi,epsv,epsa,dummy,alpha):
    """eigenvalue solver. Depending on the material parameter
    we choose isotropic, uniaxial  or a biaxial solver.
    
    Becaue the auxiliary matrix is written in the rotated frame (in the plane of incidence with phi = 0)
    We need to rotate the computed vectors using _dotr2m 
    """

    CASE = case[0]
    
    # auto determine CASE
    if CASE == 0:
        if len(epsv) == 6 and (epsv[3] != 0 or epsv[4] != 0 or epsv[5] != 0):
            # in case we use 6 component tensor, and at least one offdiagonal is not zero
            # we must treat the sample as a biaxial
            CASE = 4 # biaxial with off-diag epsilon
        elif (epsv[0] == epsv[1]):
            if epsv[1]==epsv[2]:
                CASE = 1 #isotropic
            else:
                CASE = 2 #uniaxial
        else:
            CASE = 3 #biaxial with diagonal eps
        
    R = np.empty((3,3), FDTYPE)
    
    if CASE in (1,2):
        _calc_rotations_uniaxial(phi[0],epsa,R)
        _eigenvalues_uniaxial(beta[0],epsv,R,alpha)
    else:
        _calc_rotations(phi[0],epsa,R) #store rotation matrix in Fi.real[0:3,0:3]
        eps = np.empty((6,), epsv.dtype)
        if len(epsv) == 3:
           _rotate_diagonal_tensor(R,epsv,eps)
        else: #CASE 0, we must rotate full 6-component tensor
            assert len(epsv) >= 6
            _rotate_tensor(R,epsv,eps)
        
        _eigenvalues_biaxial(beta[0],eps,alpha)
   

@nb.guvectorize([(NFDTYPE[:],NCDTYPE[:,:],NUDTYPE[:],NCDTYPE[:,:])],
                 "(),(m,n),()->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _series_field_transfer_matrix(kd, aux, order, out):
    """Computes Eq. 26 [Petelin]"""
    assert aux.shape[0] in (4,6)
    if len(aux) == 4:
        M = out
        L = aux
    else:
        M = out[1:5]
        L = aux[1:5]
        
    M[...] = 0
    
    M[0,0] = 1
    M[1,1] = 1
    M[2,2] = 1
    M[3,3] = 1
    
    ikd = 1j * kd[0]
    
    for i in range(order[0]):
        n = i+1
        if i == 0:
            tmp = L.copy()
        else:
            _dotmm4(tmp,L,tmp)
            
        scale = (ikd)**(n) / math.gamma(n+1)
        _addmms4(M,tmp,scale, M)
        
    if len(aux) == 6:
        _dotmm24(aux[0::5],M,out[0::5])
        
@nb.guvectorize([(NFDTYPE[:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(n),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                               
def _eigenvalues_field_transfer_matrix(kd, alpha, aux, out):
    """Computes the transfer matrix from eigenvalues, using Eq. 15 [Schubert]"""
    assert aux.shape[0] in (4,6)
    if len(aux) == 4:
        M = out
        L = aux
    else:
        M = out[1:5]
        L = aux[1:5]
    
    fact = 1j*kd[0]
    
    if fact == 0j:
        # return identity. 
        M[...] = 0
        
        M[0,0] = 1.
        M[1,1] = 1.
        M[2,2] = 1.
        M[3,3] = 1.
    else: 
        
        l0 = alpha[0]
        l1 = alpha[1]
        l2 = alpha[2]
        l3 = alpha[3]
            
        l02 = l0*l0
        l12 = l1*l1
        l22 = l2*l2
        l32 = l3*l3
        
        M[0,0] = 1.
        M[0,1] = l0
        M[0,2] = l02
        M[0,3] = l02 * l0
    
        M[1,0] = 1.
        M[1,1] = l1
        M[1,2] = l12
        M[1,3] = l12 * l1
        
        
        if np.abs(l2 - l0) > ATOL:   
     
            M[2,0] = 1.
            M[2,1] = l2
            M[2,2] = l22
            M[2,3] = l22 * l2
        else:
            # use derivatives instead...
            M[2,0] = 0.
            M[2,1] = 1/fact
            M[2,2] = 2 * l2 /fact
            M[2,3] = 3 *l22   / fact 
            
        if np.abs(l3 - l1) > ATOL:   
            M[3,0] = 1.
            M[3,1] = l3
            M[3,2] = l32
            M[3,3] = l32 * l3
            
        else:
            M[3,0] = 0.
            M[3,1] = 1/fact
            M[3,2] = 2*l3/fact
            M[3,3] = 3*l32   /fact         
        
        _inv4x4(M,M)
            
        f0 = np.exp(1j * kd[0] * l0)
        f1 = np.exp(1j * kd[0] * l1)
        f2 = np.exp(1j * kd[0] * l2)
        f3 = np.exp(1j * kd[0] * l3)
        
        b0 = M[0,0] * f0 + M[0,1] * f1 +  M[0,2] * f2 + M[0,3] * f3 
        b1 = M[1,0] * f0 + M[1,1] * f1 +  M[1,2] * f2 + M[1,3] * f3 
        b2 = M[2,0] * f0 + M[2,1] * f1 +  M[2,2] * f2 + M[2,3] * f3 
        b3 = M[3,0] * f0 + M[3,1] * f1 +  M[3,2] * f2 + M[3,3] * f3 
    
        #b0 = 0.5 * l22*f0 + l22*f1 -l02 * f2 -l02 * f3
        #b0 = b0/(l2+l0)/(l2-l0)
        
        #b1 = 0.5 * l23*f0 + l23*f1 -l03 * f2 -l03 * f3
        #b1 = b1/(l2+l0)/(l2-l0)/l0/l2
        
        #b2 = -0.5 * (f0+f1-f2-f3)
        #b2 = b2/(l2+l0)/(l2-l0)
        
        #b3 = -0.5 * (f0*l0-f1*l2+l0*f2-l0*f3)
        #b3 = b3/(l2+l0)/(l2-l0)/l0/l2
               
        M[...] = 0
        
        M[0,0] = b0
        M[1,1] = b0
        M[2,2] = b0
        M[3,3] = b0
        
        _addmms4(M,L,b1, M)
        
        tmp = L.copy()
        
        _dotmm4(tmp,L,tmp)
        _addmms4(M,tmp,b2, M)
        _dotmm4(tmp,L,tmp)
        _addmms4(M,tmp,b3, M)
            
    if len(aux) == 6:
        _dotmm24(aux[0::5],M,out[0::5])
        
        
@nb.guvectorize([(NCDTYPE[:],NFDTYPE[:],NCDTYPE[:])],
                 "(m),()->(m)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                                   
def _phase_matrix_vec(alpha,kd,out):
    out[...] = np.exp(NCDTYPE(1j)*kd[0]*alpha)



@nb.guvectorize([(NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(m),(n,m)->(n,m)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                                   
def eigenvectors(alpha,L,out):
    _eigenvectors(alpha,L,out)
    
    
@nb.njit([(NCDTYPE[:],NCDTYPE[:],NCDTYPE[:])]) 
def _poynting_vector(e,h,p):
    _cross(e,h,p)
    p[0] = p[0] * POYNTING_NORM
    p[1] = p[1] * POYNTING_NORM
    p[2] = p[2] * POYNTING_NORM
    
@nb.guvectorize([(NCDTYPE[:],NCDTYPE[:],NCDTYPE[:])],"(n),(n)->(n)",target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)    
def _poynting_vector_vec(e,h,p):
    _poynting_vector(e,h,p)
    
@nb.njit([NFDTYPE(NCDTYPE[:])], cache = NUMBA_CACHE)
def _field_intensity(field):
    """Computes real part of the poynting vector from the field vector"""
    return np.abs(_poynting_z_real(field))
  
@nb.njit([NCDTYPE(NCDTYPE[:])], cache = NUMBA_CACHE)
def _poynting_z(field):
    """Computes complex poynting vector from the field vector"""
    assert len(field) == 4
    tmp1 = field[0] * np.conj(field[1]) 
    tmp2 = field[2] * np.conj(field[3])
    return (tmp1-tmp2)*POYNTING_NORM   


