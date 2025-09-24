#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep  6 21:47:51 2025

@author: andrej
"""

def modal_mask(k, )

def modal_eigensystem(k, mask, **kwargs):
    k = np.asarray(k)
    #epsilon, angles = _default_epsv_epsa(epsilon, angles)
    #mask = _default_beam_mask(mask, k)
    
    #add axis
    epsilon = epsilon[...,None,:]
    angles = angles[...,None,:]
    
    betas = mask2beta(mask,k)
    phis = mask2phi(mask,k)
    
    if k.ndim == 0:
        return field_eigensystem(epsilon,angles, betas, phis, normalize = normalize)
    else:
        out = (field_eigensystem(epsilon,angles, betas[i], phis[i], normalize = normalize) for i in range(len(k0)))
        return tuple(out)
