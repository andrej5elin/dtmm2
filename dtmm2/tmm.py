"""
Transfer Matrix Method
======================

The implementation is based on standard formulation of 4x4 transfer matrix method.
Name style and code follows directly from [1] and in parts from [2] and [3].

[1] Petelin, A. & Muševič, I. , Focused beam propagation in cholesteric liquid crystals. 
    *Opt. Express* **33**, 32955–32975.
[2] D. W. Berreman, Optics in stratified and anisotropic media: 4×4-matrix formulation, 
    *J. Opt. Soc. Am.* **62**, 502 (1972).
[3] Schubert M. , Polarization-dependent optical parameters of arbitrarily anisotropic
    homogeneous layered systems, Phys. Rev. B **53**, 8 

Conventions
-----------

Field vectors
+++++++++++++

The 4x4 technique implemented here allows one to work with a 4-component state 
vector thatt we call the m vector, and the correpsonding transfer matrix is named
the M matrix. You can also work with the full vector that we call the f vector

Field vectors describing the field are:
    
    m = (Ex,Hy,Ey,Hx)^T, 
       
    f = (Hz,Ex,Hy,Ey,Hx,Ez)^T
    
You can chose which state vectors to use using the 'flavor' parameter inside
the function calls, or setting a global variable

>>> set_tmm_flavor("f") # to work with f field vectors
>>> set_tmm_flavor("m") # to work with m field vector

The ordering in the state vectors inside the field matrix is fully assured only
for non-magnetic isotropic and uniaxial systems:

Isotropic: F = [p+,p-,s+,s-] p : parallel, s : perpendicular polarization
Uniaxial:  F = [e+,e-,o+,o-] e : extraordinary, o : ordinary polarization

For any other case, only basic ordering is performed F = [+,-,+,-].

For non-magnetic systems, all field vectors are always normalized so that
size of the electric field vector (Ex,Ey,Ez) is one. For general case, the behavior
depends on the flavor setting. In case:

>>> set_tmm_flavor("f") 

Then the computed field matrices are always normalized, wheras with 

>>> set_tmm_flavor("m") 

this is not always true.

Amplitude and scattering vector
+++++++++++++++++++++++++++++++ 

    
Field vector creation/conversion functions
++++++++++++++++++++++++++++++++++++++++++

* :func:`.asvec` for field vector or scattering vector slicing
* :func:`.asmat` for field matrix  or scattering vector slicing
* :func:`.avec2fvec` for amplitude to field conversion.
* :func:`.fvec2avec` for field to amplitude conversion.

Field eigensystems
++++++++++++++++++

* :func:`.auxiliary_matrix` computes the auxiliary matrix 
* :func:`.eigensystem` computes eigensystem from the auxiliary matrix or material parameters
* :func:`.cover_matrix` computes field matrix to be used as an input or output material.

Layer/stack computation
+++++++++++++++++++++++

* :func:`.transfer_matrix` for layer matrix calculation Mi
* :func:`.multiply_matrices` for matrix multiplication M = M1.M2.M3....
* :func:`.system_matrix` for system matrix calculation Fi^-1.M.Ff

Transmission/reflection calculation 
+++++++++++++++++++++++++++++++++++

* :func:`.scattering_matrix`
* :func:`.transmit4x4` to work with the computed system  matrix
* :func:`.transfer4x4` or :func:`.transfer` for higher level interface 

Intensity and Ez Hz field
+++++++++++++++++++++++++

* :func:`.poynting` the z component of the Poynting vector.
* :func:`.intensity` the absolute value of the Poytning vector.
* :func:`.EHz` for calculation of the z component of the E and H fields.

2x2 method
----------
    
todo..

"""

from __future__ import absolute_import, print_function, division

import numpy as np
import math

from dtmm2.conf import NCDTYPE,NFDTYPE, NUDTYPE, CDTYPE, FDTYPE, NUMBA_TARGET, \
                        NUMBA_PARALLEL, NUMBA_CACHE, NUMBA_FASTMATH, DTMMConfig, deprecation
from dtmm2.rotation import  _calc_rotations_uniaxial, _calc_rotations, _rotate_diagonal_tensor, _rotate_tensor
from dtmm2.linalg import  dotmdm, dotmm, inv, dotmv
from dtmm2._linalg import _dotr2m, _dotr2v, _dotmr2, _dotjr2
from dtmm2._linalg import _dotmm4,_addmms4
from dtmm2.data import refind2eps, scalar2diagonal
from dtmm2.rotation import rotation_vector2, rotation_matrix, rotate_tensor, \
            rotate_diagonal_tensor, rotation_matrix_z, rotate_matrix,\
                _rotate_field_columns,_rotate_field_rows, _rotate_matrix
                    
            
from dtmm2.print_tools import print_progress

import dtmm2.rotation as rotation

import numba as nb
from numba import prange
import time

from dtmm2._tmm import _auxiliary_matrix_eps_vec,_auxiliary_matrix_eps_mu_vec,\
    _auxiliary_matrix_general_vec, _phase_matrix_vec, _eig_vec,\
    _series_field_transfer_matrix,_eigenvalues_field_transfer_matrix,\
    _epsilon_eigensystem_vec, _isotropic_eigensystem_vec, _beam_matrix_vec,\
        _field_eigenvalues_vec,\
            _eigenvalues_aux_vec,_epsilon_transfer_matrix_vec

from dtmm2._tmm import _auxiliary_matrix_eps,_copy_sorted, prange, Z0, sqrt, \
POYNTING_NORM, _copy_sorted2, _alphaf_uniaxial

#: default eigenfiled calculation method, can be any of AVAILABLE_FIELD_EIGENSYSTEM_METHODS keys.
FIELD_EIGENSYSTEM_METHOD = "auto"

#: maps eigenfield caluclation method string to integer
AVAILABLE_FIELD_EIGENSYSTEM_METHODS = {"auto" : 0,
                               "isotropic" : 1,
                               "uniaxial" : 2,
                               "biaxial" : 3,
                               "general" : 4,
                               "beam" : 5}

DELTA_PLUS_MATRIX = np.zeros((2,4),CDTYPE)
DELTA_PLUS_MATRIX[0,0] = 1
DELTA_PLUS_MATRIX[1,2] = 1
DELTA_MINUS_MATRIX = np.zeros((2,4),CDTYPE)
DELTA_MINUS_MATRIX[0,1] = 1
DELTA_MINUS_MATRIX[1,3] = 1

DELTA_PLUS_DIAG = np.zeros((4,),CDTYPE)
DELTA_PLUS_DIAG[0::2] = 1

DELTA_MINUS_DIAG = np.zeros((4,),CDTYPE)
DELTA_MINUS_DIAG[1::2] = 1

TMM_SETTINGS = {"direction" : "->",
                "flavor" : "m",
                "norm" : "default"}

def set_tmm_direction(s):
    """Sets desired direction of propagation of the state vector m or f"""
    old = TMM_SETTINGS["direction"]
    if s in ("->","<-"):
        TMM_SETTINGS["direction"] = s
    else:
        raise ValueError("Transfer direction should be either '->' or '<-'")
    return old

def get_tmm_direction():
    """Returns direction of propagation of the state vector m or f"""
    return TMM_SETTINGS["direction"]

def set_tmm_flavor(s):
    """Sets desired field vector flavor, either 'm' or 'f'"""
    old = TMM_SETTINGS["flavor"]
    if s in ("m","f"):
        TMM_SETTINGS["flavor"] = s
    else:
        raise ValueError("Transfer flavor should be either 'm' or 'f'")
    return old

def get_tmm_flavor():
    """Returns field vector flavor."""
    return TMM_SETTINGS["flavor"]

def set_tmm_field_norm(s):
    """Sets desired normalization of the field vectors. This only affects
    how cover matrices are normalized"""
    old = TMM_SETTINGS["norm"]
    if s in ("fresnel","default"):
        TMM_SETTINGS["norm"] = s
    else:
        raise ValueError("Field norm should be either 'fresnel' or 'default'")
    return old

def get_tmm_field_norm():
    """Returns field normalization name""" 
    return TMM_SETTINGS["norm"]

# available mode parameters.
_mode_int = {"r" : +1, "t" : +1, 1 : 1, -1 : -1}
_mode_int_none = {"b" : None, None : None}
_mode_int_none.update(_mode_int)

_m1 = np.array([[1.,0,0,0],
         [0,1,0,0],
         [0,0,1,0],
         [0,0,0,1],
         [0,0,0,0],
         [0,0,0,0],
         [0,0,0,0],
         [0,0,0,0]])

_m0 = np.array([[1.,0,0,0,0,0,0,0],
               [0,0,0,0,0,1,0,0],
               [0,0,1,0,0,0,0,0],
               [0,0,0,0,0,0,0,1]])    


def _mode_to_int_or_none(mode):
    try:
        return _mode_int_none[mode]
    except KeyError:
        raise ValueError("Invalid propagation mode '{}'.".format(mode))

def _mode_to_int(mode):
    try :
        return _mode_int[mode]
    except KeyError:
        raise ValueError("Invalid propagation mode '{}'.".format(mode))
        
def asmat(mat, flavor = "m", copy = False):
    """Returns a view (or copy) of the input matrix.
    
    Parameters
    ----------
    mat : (...,6,4) or (...,4,4) ndarray
        Input field matrix (or scattering matrix) array
    flavor : str
        A single character or a combination of a character and '+' or '-':
            'f','f+','f-' : column vectors f, f+ or f- (needs a 6x4 matrix)
            'm','m+','m-' : column vectors m, m+ or m-
            'z','z+','z-' : column vectors z, z+ or z- (needs a 6x4 matrix)
            's+','s-' : scattering matrices S+,S- from a 4x4 S matrix 
            't+','t-' : transmission coefficients matrices t+,t- from a 4x4 S matrix 
            'r+','r-' : reflection coefficients matrices t+,t- from a 4x4 S matrix 
    copy : bool, optional
        Whether to copy data, instead of returning a slice view.
        
    Returns
    -------
    out : ndarray
        A slice view into the requested matrix. No copy is made by default.
        
    Raises
    ------
    ValueError
        In case the requested transform is not possible.
    """
    mat = np.asarray(mat, CDTYPE)
    if flavor.startswith("f") or flavor.startswith("z"):
        allowed_shapes = [(6,4)]
    elif flavor.startswith("m"):
        allowed_shapes = [(6,4),(4,4)]
    else: 
        allowed_shapes = [(4,4)]

    if mat.shape[-2:] not in allowed_shapes:
        raise ValueError(f"Matrix shape is different from the allowed shape {allowed_shapes}")
        
    if flavor.startswith("m"):
        if mat.shape[-2] == 6:
            mat = mat[...,1:5,:]
    elif flavor.startswith("z"):
        mat = mat[...,0::5,:]
                  
    if flavor in ("f","m","z","s"):
        out = mat
    elif flavor in ("f+","m+","s+","z+"):
        out = mat[...,::2]
    elif flavor in ("f-","m-","s-","z-"):
        out = mat[...,1::2]  
    elif flavor == "t":
        out = mat[...,0::2,:] 
    elif flavor == "t+":
        out = mat[...,0::2,0::2]  
    elif flavor == "t-":
        out = mat[...,1::2,1::2] 
    elif flavor == "r":
        out = mat[...,1::2,:]     
    elif flavor == "r+":
        out = mat[...,1::2,0::2]  
    elif flavor == "r-":
        out = mat[...,0::2,1::2]          
    else:
        raise ValueError(f"Invalid flavor '{flavor}'.")
    if copy:
        return out.copy()
    else:
        return out
        
def asfmat(fmat, copy = False):
    return asmat(fmat,"f", copy)
        
def asmmat(fmat, copy = False):
    return asmat(fmat,"m",copy)
    
def aszmat(fmat, copy = False):
    return asmat(fmat,"z",copy)
    
def asvec(vec, flavor = "m", copy = False):
    """Returns a view (or copy) of the input vector.
    
    Parameters
    ----------
    vec : (...,6) or (...,4) ndarray
        Input field vector f or m, or amplitude vector a or s
    flavor : str
        A single character or a combination of a character and '+' or '-': 
            'f' : f vector
            'm' : m vector view of f
            'z' : z vector view of f
            'e' : e vector view of f
            'h' : h vector view of f 
            'a+','a-' : vectors a+ or a- view of a
            's+','s-' : vectors s+ or s- view of s      
    copy : bool, optional
        Whether to copy data, instead of returning a slice view.
        
    Returns
    -------
    out : ndarray
        A slice view into the requested matrix. No copy is made by default.
        
    Raises
    ------
    ValueError
        In case the requested transform is not possible.
    """
    vec = np.asarray(vec, CDTYPE)
    
    if flavor.startswith("f") or flavor.startswith("z"):
        allowed_shapes = (6,)
    elif flavor.startswith("m") or flavor.startswith("h") or flavor.startswith("e"):
        allowed_shapes = (6,4)
    else:
        allowed_shapes = (4,)
        
    if vec.shape[-1] not in allowed_shapes:
        raise ValueError(f"Vector shape[-1] is different from the allowed shapes {allowed_shapes}")
        
    if flavor.startswith("m"):
        if vec.shape[-1] == 6:
            vec = vec[...,1:5]
    elif flavor.startswith("z"):
        vec = vec[...,0::5]

    elif flavor.startswith("a") or flavor.startswith("s"):
        if vec.shape[-1] != 4:
            raise ValueError(f"Invalid vector shape for flavor '{flavor}'")        
            
    if flavor in ("f","m","a","z","s"):
        return vec
    elif flavor in ("a+","m+","s+"):
        return vec[...,::2]
    elif flavor in ("a-","m-","s-"):
        return vec[...,1::2]  
    elif flavor == "e":
        if vec.shape[-1] == 4:
            return vec[...,0::2]
        else:
            return vec[...,1::2]
    elif flavor == "h":
        if vec.shape[-1] == 4:
            return vec[...,-1::-2]
        else:
            return vec[...,-2::-2]
    else:
        raise ValueError(f"Invalid flavor '{flavor}'.")
 
def asfvec(fvec, copy = False):
    return asvec(fvec, "f", copy)     
 
def aszvec(fvec, copy = False):
    return asvec(fvec, "z", copy)   
 
def asmvec(fvec, copy = False):
    return asvec(fvec, "m", copy)

def asevec(fvec, copy = False):
    return asvec(fvec, "e", copy)

def ashvec(fvec, copy = False):
    return asvec(fvec, "h", copy)

def auxiliary_matrix(beta = None, phi = None, epsilon = None, mu = None, 
                     rho= None, rho_prime = None, angles = None, flavor = None, out = None):
    """Computes auxiliary matrix L for refraction in a plane determined by the
    wave propagation vector (beta_x,beta_y) = beta(cos(phi),sin(phi))
    For symmetric tensors and non-magnetic systems it computes Eq. 57 [Petelin], 
    for any other case (magnetic or with optical activity or for non-symmetric
    tensors) it takes the form of Eq. 23 [Berreman].
    
    Broadcasting rules apply. 
    
    Parameters
    ----------
    beta : float
        The plane wave beta parameter (size of the propagation vector)
    phi : float, optional
        Orientation of the refraction plane with respect to the x axis.
    epsilon : ndaray
        The permitivity tensor. Must be defined as a 6-component vector
        (eps_xx,eps_yy,eps_zz,eps_xy,eps_xz,eps_yz). If any of the rho or rho_prime
        are set, it must be written as a 3x3 matrix instead.
    mu : ndaray, optional
        The permeability tensor. Must be defined as a 6-component vector
        (mu_xx,mu_yy,mu_zz,mu_xy,mu_xz,mu_yz). If any of the rho or rho_prime
        are set, it must be written as a 3x3 matrix instead.       
    rho : ndaray, optional
        A 3x3 matrix describing optical activity relation between B and E, as 
        per Eq.6 [Berreman]
    rho_prime : ndaray, optional
        A 3x3 matrix describing optical activity relation between D and H, as 
        per Eq.6 [Berreman] 
    angles : ndarray
        A three-component vector describing the Three Euler angles for rotation
        of the tensors (or matrices) epsilon, mu, rho and rho_prime.
    flavor : str, optional
        Either 'm' (default) or 'f'. If set to 'f', it returns a matrix of shape 
        6x4, where the inner 4x4 matrix describes the usual L matrix, while the
        first row and last rows are the rows of Pz matrix (Eq. 19).
    out : ndarray, optional
        Output array
       
    Returns
    -------
    out : ndarray
        A 4x4 or a 6x4 matrix, depending on the flavor setting.
    """
    beta, phi = _default_beta_phi(beta,phi)
    
    if flavor is None:
        flavor = get_tmm_flavor()
        
    if flavor == "m":
        _dummy = _dummy_array44
    elif flavor == "f":
        #returns also Pz matrix
        _dummy = _dummy_array64
    elif flavor == "z":
        _dummy = _dummy_array24
    else:
        raise ValueError(f"Unknown flavor: '{flavor}'")
        
    if rho is None and rho_prime is None:
        epsilon, angles = _default_epsilon_angles(epsilon, angles)
        if mu is None:
            # nonmagnetic symmetric tensors
            return _auxiliary_matrix_eps_vec(beta,phi,epsilon,angles,_dummy,out)
        else:
            # magnetic symmetric tensors
            return _auxiliary_matrix_eps_mu_vec(beta,phi,epsilon,mu,angles,_dummy,out)
    else:
        angles = _default_angles(angles)
        # general case with optical activity
        return _auxiliary_matrix_general_vec(beta,phi,epsilon,mu,rho,rho_prime,angles,_dummy,out)
    
def general_eigensystem(aux, flavor = None, **kwargs):
    """Computed the alpha vector and field matrix F from the 6x4 or 4x4 auxiliary 
    matrix. It solves the eigenvalue problem Eq. 6 [Petelin] using numerical
    eigensolver. For uniaxial or biaxial non-magnetic systems use 
    :func:`epsilon_eigensystem`, which uses analytical approach. For isotropic
    magnetic systems, you can use :func:`isotropic_eigensystem`
    
    If aux matrix is calculated using flavor = "m" it returns the F matrix with 
    eigenvectors m =(Ex,Hy,Ey,Hx)^T
    If aux matrix is calculated using flavor = "f" it returns the F matrix with 
    eigenvectors f = (Hz,Ex,Hy,Ey,Hx,Ez)^T
    
    Parameters
    ----------
    aux : ndarray
        Auxiliary matrix L. Can be a 4x4 or a 6x4 matrix.
    flavor : str, optional
        Output flavor, either 'm' or 'f'. If not set, flavor is determined
        from get_tmm_flavor()
        
    Returns
    -------
    alpha, F : ndarray, ndarray
        An eigenvalue (alpha) vector and the field matrix F
    """
    if flavor is None:
        flavor = get_tmm_flavor()
    
    if flavor.startswith("f"):
        if aux.shape[-2] != 6:
            raise ValueError(f"Invalid input matrix for a given flavor '{flavor}'")
            
    if get_tmm_field_norm() == "fresnel":
        if aux.shape[-2] != 6:
            raise ValueError("Fresnel normalization requires 6x4 input matrix")
    
    with np.errstate(all='ignore'):
        alpha, F = _eig_vec(aux,**kwargs)
    out = alpha, asmat(F, flavor)
    return out

def general_eigensystem_inv(*args,**kwargs):
    """Same as general_eigensystem, but returns also the inverse of the field matrix"""
    out = kwargs.pop("out", None)
    if out is not None:
        a,f,fi = out
        kwargs["out"] = (a,f)
        general_eigensystem(*args,**kwargs)
        inv(f, out = fi)
    else:
        a,f = general_eigensystem(*args,**kwargs)
        fi = inv(f)
    return a,f,fi

def isotropic_eigensystem(beta = None, phi = None, n = 1, mu = None, flavor = None, **kwargs):
    if n is not None:
        if mu is None:
            mu = 1.
        epsilon = n**2/mu
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    rv = rotation_vector2(phi)    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    a, f  = _isotropic_eigensystem_vec(beta,phi,rv,epsilon,mu,_dummy_array,**kwargs)
    return a, asmat(f,flavor = flavor)

def isotropic_eigensystem_inv(*args,**kwargs):
    """Same as isotropic_eigensystem, but returns also the inverse of the field matrix"""
    out = kwargs.pop("out", None)
    if out is not None:
        a,f,fi = out
        kwargs["out"] = (a,f)
        isotropic_eigensystem(*args,**kwargs)
        inv(f, out = fi)
    else:    
        a,f = isotropic_eigensystem(*args,**kwargs)
        fi = inv(f)
    return a,f,fi
    
def epsilon_eigensystem(beta = None, phi = None,  epsilon = None, angles = None, flavor = None, symmetry = "auto", **kwargs):
    """Computes alpha and field arrays (eigen values and eigen vectors arrays).
    
    
    The computation is quivalent to:
    
    >>> alpha, F = eigensystem(auxiliary_matrix(epsilon = epsilon, angles = angles,beta = beta, phi = phi))
    
    If flavor is "m" it returns the F matrix with eigenvectors m =(Ex,Hy,Ey,Hx)^T
    If flavor is "f" it returns the F matrix with eigenvectors f = (Hz,Ex,Hy,Ey,Hx,Ez)^T
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    epsilon : (...,3) array or (..., 6) array, optional
        Permitivity tensor eigenvalues array (defaults to unity), or full dielectric
        tensor array (diagonal and off-diagonal values)
    angles : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)) for 
        rotation of the epsilon tensor to laboratory frame.
    out : (ndarray,ndarray), optional
        Output arrays.
       
    Returns
    -------
    alpha, fieldmat: (ndarray, ndarray)
        Eigen values and eigen vectors arrays. 
        
    Notes
    -----
    This is the preffered way of computing the field matrices for isotropic and
    uniaxial symmetry for non-magnetic systems, for which we use algebraic
    equations instead of numerical eig solver. 
    """

    if flavor is None:
        flavor = get_tmm_flavor()   

    beta, phi = _default_beta_phi(beta,phi)
    epsv, epsa = _default_epsilon_angles(epsilon, angles)
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[symmetry]
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    a, f  = _epsilon_eigensystem_vec(case,beta,phi,epsv,epsa,_dummy_array,**kwargs)

    return a, asmat(f,flavor = flavor)
        
def epsilon_eigenvalues(beta = None, phi = None,  epsilon = None, angles = None, flavor = None, symmetry = "auto",**kwargs):
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[symmetry]
    epsv, epsa = _default_epsilon_angles(epsilon, angles)
    out  = _field_eigenvalues_vec(case,beta,phi,epsv,epsa,_dummy_array,**kwargs)
    return out

def epsilon_transfer_matrix(kd, beta = None, phi = None,  epsilon = None, angles = None, flavor = None, symmetry = "auto",**kwargs):
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[symmetry]
    epsv, epsa = _default_epsilon_angles(epsilon, angles)
    out  = _epsilon_transfer_matrix_vec(case,kd,beta,phi,epsv,epsa,_dummy_array,**kwargs)
    return out

def epsilon_eigenvalues_aux(beta = None, phi = None,  epsilon = None, angles = None, flavor = None, symmetry = "auto", **kwargs):
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44 
    epsv, epsa = _default_epsilon_angles(epsilon, angles)
    
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[symmetry]
    out = _eigenvalues_aux_vec(case,beta,phi,epsv,epsa,_dummy_array,**kwargs)
    
    return out
    
def eigensystem(*args, **kwargs):
    if len(args) == 0:
        return epsilon_eigensystem(**kwargs)
    else:
        return general_eigensystem(*args,**kwargs)

def eigensystem_inv(*args,**kwargs):
    """Computes eigensystem and the inverse of the egenvector matrix. 
    This is equivalent to:
    
    >>> a,f = eigensystem(...)
    >>> fi = inv(f)
    """
    out = kwargs.pop("out", None)
    if out is not None:
        a,f,fi = out
        kwargs["out"] = (a,f)
        eigensystem(*args,**kwargs)
        inv(asmmat(f), out = fi)
    else:
        a,f = eigensystem(*args,**kwargs)
        fi = inv(asmmat(f))
    return a,f,fi
    
def eigenvalues(*args,**kwargs):
    if len(args) == 0:
        return epsilon_eigenvalues(**kwargs)  
    else:
        out = kwargs.pop("out", None)
        if out is not None:
            out = out, None
            kwargs["out"] = out
        return general_eigensystem(*args,**kwargs)[0]

def eigenvalues_aux(*args,**kwargs):
    if len(args) == 0:
        return epsilon_eigenvalues_aux(**kwargs)  
    else:
        out = kwargs.pop("out", None)
        if out is not None:
            raise ValueError("Specifying output array out is not supported")
        alpha = general_eigensystem(*args,**kwargs)[0]
        return alpha, args[0]
  
def cover_matrix(**kwargs):
    """Returns the cover matrix using :func:`.eigensystem` 
    """
    normalize = True if get_tmm_field_norm() == "default" else False
    out = kwargs.pop("out",None)
    if out is not None:
        kwargs["out"] = (None,out)
    _, f = eigensystem(**kwargs)
    if normalize == True:
        # intensity normalization
        normalize_field_matrix(f,out = f)
    return f

def isotropic_cover_matrix(**kwargs):
    """Returns the cover matrix using :func:`.isotropic_eigensystem` 
    """
    normalize = True if get_tmm_field_norm() == "default" else False
    out = kwargs.pop("out",None)
    if out is not None:
        kwargs["out"] = (None,out)
    _, f = isotropic_eigensystem(**kwargs)
    if normalize == True:
        # intensity normalization
        normalize_field_matrix(f,out = f)
    return f

def beam_matrix(beta = None, phi = None, n = 1, mu = None, flavor = None):
    if n is not None:
        if mu is None:
            mu = 1.
        epsilon = n**2/mu
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    rv = rotation_vector2(phi)    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    f  = _beam_matrix_vec(beta,phi,rv,epsilon,mu,_dummy_array)
    return asmat(f,flavor = flavor)

def field_matrix(*args,**kwargs):
    _, f = eigensystem(*args,**kwargs)
    return f

def isotropic_field_matrix(*args,**kwargs):
    _, f = isotropic_eigensystem(*args,**kwargs)
    return f

def alpha_matrix(*args,**kwargs):
    a, _ = eigensystem(*args,**kwargs)
    return a

def isotropic_alpha_matrix(*args,**kwargs):
    a, _ = isotropic_eigensystem(*args,**kwargs)
    return a

@nb.vectorize([NCDTYPE(NFDTYPE,NCDTYPE)], target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                                   
def _alpha_scalar_vec(beta,n):
    return np.sqrt(n**2-beta**2)

def alpha_scalar(beta = 0, n = 1, **kwargs):
    return _alpha_scalar_vec(beta,n,**kwargs)
    
def transfer_matrix(kd, *matrices, method = "eigensystem", overwrite_x = False, **kwargs):
    """Computes field transfer matrix M using either analytical approach
    from the field matrix (Eq 12. [1]) , or a numerical approach from the 
    auxiliary matrix (Eq. 26). The choice of the method is set by the 'method' 
    argument. Whether it treats forward transform or backward transform is defined
    by the set_transfer_direction 
    
    Set transform direction:
    
    >>> tmm.set_transfer_direction("->") # forward transform
    >>> tmm.set_transfer_direction("<-") # backward transform
    
    Perform calculation:
    
    >>> alpha, F = tmm.eigensystem(...)
    >>> M = transfer_matrix(1,alpha,F)
    
    or
    
    >>> eig = eigensystem(,,,)
    >>> M =transfer_matrix(1,eig)  
    
    or
    
    >>> aux = auxiliary_matrix(...)
    >>> M = transfer_matrix(0.1,aux, method = "numerical", order = 2) 
    
    Parameters
    ----------
    
    kd : float
        The relative phase propagation distance (wavenumber k times distance d)
    matrices: [(ndarray,ndarray)] or [ndarray,...]
        Input depends on the method selection. For 'analytical' method, matrices
        should constist of either a single element [(alpha, F)] or [(alpha, F, Fi)] 
        as returned from the eigensolver, or two or three individual arrays: [alpha, F] or
        [alpha, F, Fi]. For 'numerical' method, matrices is the auxiliary matrix
    method : str, optional
        Either 'eigensystem' (default) or 'eigenvalues' or 'numerical'
    **kwargs
        For the "numerical" method, the function accepts 'order' kwarg, that 
        defines the order of series expansion.
        
    Returns
    -------
    out : ndarray
        The field transfer matrix M
        
    """
    
    if method in ("eigensystem",):
        out = kwargs.pop("out",None)
        if len(matrices) == 1:
            matrices = matrices[0]
            if len(kwargs)>0:
                raise ValueError("Invalid usage of kwargs")
        elif len(matrices) == 0:
            return epsilon_transfer_matrix(kd,**kwargs)
            
        if len(matrices) == 3:
            alpha, F, Fi = matrices
        elif len(matrices) == 2:
            alpha, F = matrices
            Fi = inv(asmmat(F))
        else:
            raise ValueError("No valid input matrices.")
            
        _out = alpha if overwrite_x else None
        phi = phase_matrix(alpha, kd, out = _out)
        
        if out is None:
            out = F if overwrite_x else None
        return dotmdm(F,phi,Fi, out = out)
    
    elif method in ("eigenvalues",):
        out = kwargs.pop("out",None)
        if len(matrices) == 1:      
            matrices = matrices[0]
            if len(kwargs)>0:
                raise ValueError("Invalid usage of kwargs")
        elif len(matrices) == 0:
            matrices  = eigenvalues_aux(**kwargs) 
            overwrite_x = True
            if out is None:
                out = matrices[1]
            
        if len(matrices) == 2:
            alpha, L = matrices
            if out is None:
                out = L if overwrite_x else None   
                
            kwargs = {"out" : out} if out is not None else {}
            return _eigenvalues_field_transfer_matrix(kd, alpha, L, **kwargs)
        else:
            raise ValueError("Input must be a valid eigenvalue matrix and the auxiliary matrix.")            

    elif method in ("numerical",):
        order = kwargs.pop("order",2)
        if len(matrices) == 1:
            out = kwargs.pop("out",None)
            L, = matrices
            if len(kwargs)>0:
                raise ValueError("Invalid usage of kwargs")
        elif len(matrices) == 0:
            L = auxiliary_matrix(**kwargs)
            overwrite_x = True
            out = kwargs.pop("out",L)
        else:
            raise ValueError("Input must be a valid auxiliary matrix.")
        if out is None:
            out = L if overwrite_x else None  
        kwargs = {"out" : out} if out is not None else {}
        return _series_field_transfer_matrix(kd, L, order, **kwargs)
    else: 
        raise ValueError(f"Invalid method '{method}'")
        
DIAGONAL_MATRIX = np.ones(4,dtype = CDTYPE)
IDENTITY_MATRIX = np.eye(4,dtype = CDTYPE)
IDENTITY_MATRIX6 = np.zeros((6,4),dtype = CDTYPE)
IDENTITY_MATRIX6[1:5] = IDENTITY_MATRIX

def _get_out(a,b,out):
    if out is not None and np.broadcast(a,b).shape == out.shape:
        return out
    
def multiply_matrices(matrices):
    """Perform matrix multiplication according to Eq. 21 or Eq 22 [1]. That is,
    For forward transform it performs Mn...M2.M1, for backward transform, it
    performs M1.M2...Mn. Use :func:`set_tmm_direction` to define transform direction.
    
    
    Parameters
    ----------
    matrices : iterable
        Any kind of iterable object that yields (...6,4) or (...,4,4) matrices
        
    Returns
    -------
    out : ndarray
        Output (...6,4) or (...,4,4) transfer matrix
    """    

    #just to make it work, return identity matrix

    if get_tmm_direction() == "<-":
        reverse = True
    else:
        reverse = False

    _a = None
    
    a64 = None
    
    for i,a in enumerate(matrices):
        if _a is None:
            if reverse:
                a64 = a
            _out = dotmm(IDENTITY_MATRIX, IDENTITY_MATRIX) 
        else:
            _a = asmmat(_a)
            if reverse:
                _out = dotmm(_out,_a)
            else:
                _out = dotmm(_a,_out)
        _a = a
        if not reverse:
            a64 = a
        
    if a64 is not None:
        # only the last (or first) matrix is allowed to be 6x4,     
        _out = dotmm(a64,_out)
    
        return _out
    
@nb.vectorize([NCDTYPE(NCDTYPE,NFDTYPE)], target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                                   
def phase_scalar(alpha,kd):
    return np.exp(NCDTYPE(1j)*kd*alpha)
                       
def phase_matrix(alpha, kd, out = None):
    """Computes a diagonal matrix from eigenvalue matrix alpha 
    and wavenumber. 
    
    The output is a diagonal, that is, a vector of length 4, depending on
    the input alpha array.
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    alpha : array
        The eigenvalue alpha array of shape (...,4).
    kd : float
        The kd phase value (layer thickness times wavenumber in vacuum).
    out : ndarray, optional
        Output array where results are written.
        
    Returns
    -------
    diag : array
        Phase diagonal matrix of shape (...,4).
    """     
    return _phase_matrix_vec(alpha,kd, out = out) 


def delta_plus_matrix():
    return DELTA_PLUS_MATRIX

def delta_minus_matrix():
    return DELTA_MINUS_MATRIX

def projection_matrix(fmat, flavor = "m+"):
    """Computres projection matrices for conversion from m (or f) vectors.
    Equations 15,17 and 18 [Petelin]
    
    Parameters
    ----------
    fmat : ndarray
        The field matrix F
    flavor : str
        Projection matrix flavor defines output space coordinates. Either
        'a+' for P_a^+, 'm+' for P_m^+, 'a-' for P_a^-, and 'm-' for P_m^-.
        If the field matrix is of shape 6x4, then top and bottom rows are for
        the z components. Option 'z' gives you P_z matrix. You can also use
        'f+', 'f-', 'z+', 'z-'. 
    """ 
    if flavor.startswith("m"):
        if flavor == "m+":
            d = DELTA_PLUS_DIAG
        elif flavor == "m-":
            d = DELTA_MINUS_DIAG
        elif flavor != "m":
            raise ValueError(f"Unknown flavor {flavor}")
            
        fmat = asmmat(fmat)
        fmati = inv(fmat)
        if flavor == "m":
            return dotmm(fmat,fmati)
        else:
            return dotmdm(fmat,d,fmati)
    
    elif flavor.startswith("f"):
        if fmat.shape[-2] != 6:
            raise ValueError(f"Invalid field matrix for a given flavor {flavor}.")
        if flavor == "f+":
            d = DELTA_PLUS_DIAG
        elif flavor == "f-":
            d = DELTA_MINUS_DIAG
        elif flavor != "f":
            raise ValueError(f"Unknown flavor {flavor}")
        fmati = inv(asmmat(fmat))
        if flavor == "f":
            return dotmm(fmat,fmati)
        else:
            return dotmdm(fmat,d,fmati)
    
    elif flavor.startswith("a"):
        fmat = asmmat(fmat)
        fmati = inv(fmat)
        if flavor == "a":
            return fmati
        elif flavor == "a+":
            dmat = DELTA_PLUS_MATRIX
        elif flavor == "a-":
            dmat = DELTA_MINUS_MATRIX
        else:
            raise ValueError(f"Unknown flavor {flavor}")
        return dotmm(dmat,fmati)  
    
    elif flavor.startswith("z"):
        if fmat.shape[-2] != 6:
            raise ValueError(f"Invalid field matrix for a given flavor {flavor}.")
            
        zmat = aszmat(fmat)

        if flavor == "z+":
            d = DELTA_PLUS_DIAG
        elif flavor == "z-":
            d = DELTA_MINUS_DIAG
        elif flavor != "z":
            raise ValueError(f"Unknown flavor {flavor}")
        fmati = inv(asmmat(fmat))
        if flavor == "z":
            return dotmm(zmat,fmati)
        else:
            return dotmdm(zmat,d,fmati)
        
def system_matrix(M = None, Fi = None, Ff = None, Fi_i = None, Ff_i = None,  out = None):
    """Computes a system matrix from a characteristic matrix. 
    For backward transfer it does Fin-1.C.Fout
    For forward transfer it does Fout-1.C.Fin
    
    Parameters
    ----------
    M : (...,4,4) array, optional
        Characteristic matrix.
    Fi : (...,4,4) array
        Input field matrix array.
    Ff : (...,4,4) array
        Output field matrix array.
    Fi_i : (...,4,4) array, optional
        Inverse of the input field matrix array.
    Ff_i : (...,4,4) array, optional
        Inverse of the output field matrix array.    
    out : ndarray, optional
        Output array where results are written.
              
    Returns
    -------
    out : (...,4,4) ndarray
        System matrix
    """
    cmat = M
    fmatin = Fi
    fmatini = Fi_i
    fmatout = Ff
    fmatouti = Ff_i
    
    if get_tmm_direction() == "->":
        #matrices roles are reversed
        fmatin, fmatini, fmatout, fmatouti = fmatout, fmatouti, fmatin ,fmatini
        
    if fmatini is None:
        if fmatin is None:
            fmatin = f_iso()
            
        fmatin = asmmat(fmatin)
        fmatini = inv(fmatin)
    if fmatout is None:
        if fmatouti is not None:
            fmatout = inv(fmatouti)
        else:
            fmatout = fmatin
            
    fmatout = asmmat(fmatout)
    
    
    if cmat is not None:
        cmat = asmmat(cmat)
        out = dotmm(fmatini,cmat,out = out)
        return dotmm(out,fmatout,out = out)
        # if cmat.shape[-1] == 8:
        #     dotmm(fmatini,cmat[...,0:4,0:4],out = cmat[...,0:4,0:4])
        #     dotmm(cmat[...,0:4,0:4],fmatout,out = cmat[...,0:4,0:4])
        #     dotmm(fmatini,cmat[...,4:8,4:8],out = cmat[...,4:8,4:8])
        #     dotmm(cmat[...,4:8,4:8],fmatout,out = cmat[...,4:8,4:8])
        #     if out is None:
        #         out = np.empty_like(cmat[...,0:4,0:4])
            
        #     out[...] = dotmm(_m0,dotmm(cmat,_m1))
        #     return out

        # else:
        #     out = dotmm(fmatini,cmat,out = out)
        #     return dotmm(out,fmatout,out = out)  
    else:
        return dotmm(fmatini,fmatout,out = out)
          
def scattering_matrix(A, flavor = "s", out = None):
    """Computes a 4x4 scattering matrix.
    
    Parameters
    ----------
    A : (...,4,4) array
        System matrix.
    flavor : str, optional
        Matrix flavor, can be any of s,s+,s-,t,t+,t-,r,r+,r-. 

    out : ndarray, optional
        Output array where results are written.
    """
    smat = A
    m1 = np.zeros_like(smat)
    m2 = np.zeros_like(smat)
    #fill diagonals
    if get_tmm_direction() == "<-":
        for i in range(smat.shape[-1]//2):
            m1[...,i*2+1,i*2+1] = 1.
            m2[...,i*2,i*2] = -1.
        m1[...,:,0::2] = -smat[...,:,0::2]
        m2[...,:,1::2] = smat[...,:,1::2]
    else:
        for i in range(smat.shape[-1]//2):
            m1[...,i*2,i*2] = 1.
            m2[...,i*2+1,i*2+1] = -1.   
        m1[...,:,1::2] = -smat[...,:,1::2]
        m2[...,:,0::2] = smat[...,:,0::2]

    m1 = inv(m1)
    
    if flavor.startswith("s"):
        f2 = flavor
        f1 = "s"
    elif flavor in ("t+","r-"):
        f1 = "t"
        f2 = "s" + flavor[1:]
    elif flavor in ("t-","r+"):
        f1 = "r"
        f2 = "s" + flavor[1:]  
    else:
        raise ValueError(f"Invalid scattering matrix flavor '{flavor}'")
        
    return dotmm(asmat(m1,f1),asmat(m2,f2), out = out)

def transmission_matrix(S, direction = None, out = None):
    if direction is None: 
        direction = get_tmm_direction() 
    else:
        if direction not in ("->","<-"):
            raise ValueError(f"Invalid direction '{direction}'")
    
    if out is None:
        out = np.empty_like(S)
    
    tp = asmat(out,"t+")
    tm = asmat(out,"t-")
    rp = asmat(out,"r+")
    rm = asmat(out,"r-")    

    if direction == "->":
        tp[...] = asmat(S,"t+")
        inv(asmat(S,"t-"), out = tm)
        dotmm(asmat(S,"r-"),tm, out = rm)
        rp[...] = 0
    else:
        tm[...] = asmat(S,"t-")
        inv(asmat(S,"t+"), out = tp)
        dotmm(asmat(S,"r+"),tp, out = rp)
        rm[...] = 0
    return out
    
def reflection_matrix(S, direction = None, out = None):
    if direction is None: 
        direction = get_tmm_direction() 
    else:
        if direction not in ("->","<-"):
            raise ValueError(f"Invalid direction '{direction}'")
            
    if out is None:
        out = np.empty_like(S)
        
    tp = asmat(out,"t+")
    tm = asmat(out,"t-")
    rp = asmat(out,"r+")
    rm = asmat(out,"r-") 

    if direction == "->":
        rp[...] = asmat(S,"r+")
        rm[...] = 0
        tp[...] = 0
        tm[...] = 0
        
        out[...,0,0] += 1
        out[...,1,1] = 1
        out[...,2,2] += 1
        out[...,3,3] = 1
    else:
        rm[...] = asmat(S,"r-")
        rp[...] = 0
        tp[...] = 0
        tm[...] = 0
        
        out[...,0,0] += 1
        out[...,1,1] = 1
        out[...,2,2] += 1
        out[...,3,3] = 1
       
    return out  

def output_matrix(M = None, Fi = None, Ff = None, out = None):
    """
    
    Parameters
    ----------
    M : (...,4,4) array, optional
        Characteristic matrix.
    Fi : (...,4,4) array
        Input field matrix array.
    Ff : (...,4,4) array
        Output field matrix array.
    Fi_i : (...,4,4) array, optional
        Inverse of the input field matrix array.
    Ff_i : (...,4,4) array, optional
        Inverse of the output field matrix array.    
    out : ndarray, optional
        Output array where results are written.
              
    Returns
    -------
    out : (...,4,4) ndarray
        System matrix
    """
    
    direction = get_tmm_direction() 

    if direction == "->":
        #matrices roles are reversed
        Fi_i = inv(asmmat(Fi))
        Ff_i = None
    else:
        Ff_i = inv(asmmat(Ff))
        Fi_i = None
        
    A  = system_matrix(M,Fi,Ff,Fi_i = Fi_i, Ff_i = Ff_i)
    S = scattering_matrix(A, out = A)
    t = transmission_matrix(S, direction, out = S)
    if direction == "->":
        dotmm(t,Fi_i, out = t)
        return dotmm(Ff,t, out = out)
    else:
        dotmm(t,Ff_i, out = t)
        return dotmm(Fi,t, out = out)  

def input_matrix(M = None, Fi = None, Ff = None, out = None):
    direction = get_tmm_direction() 

    if direction == "->":
        #matrices roles are reversed
        Fi_i = inv(asmmat(Fi))
        Ff_i = None
    else:
        Ff_i = inv(asmmat(Ff))
        Fi_i = None
        
    A  = system_matrix(M,Fi,Ff,Fi_i = Fi_i, Ff_i = Ff_i)
    S = scattering_matrix(A, out = A)
    r = reflection_matrix(S, direction, out = S)
    if direction == "->":
        dotmm(r,Fi_i, out = r)
        return dotmm(Fi,r, out = out)
    else:
        dotmm(r,Ff_i, out = r)
        return dotmm(Ff,r, out = out)  
    
    
     
# low level implementations and worker functions for the auxiliary matrix
#------------------------------------------------------------------------

# @nb.njit([(NFDTYPE,NCDTYPE,NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
# def _f_iso(beta,eps,F):
#     """computes eigenvalue alpha and eigenvector field matrix of isotropic material"""
#     #n = eps0[0]**0.5
#     aout = sqrt(eps-beta**2)
#     if aout != 0.:
#         gpout = eps/aout
#         gsout = -aout
#         F[0,0] = 0.5 
#         F[0,1] = 0.5
#         F[0,2] = 0.
#         F[0,3] = 0.
#         F[1,0] = 0.5 * gpout 
#         F[1,1] = -0.5 * gpout 
#         F[1,2] = 0.
#         F[1,3] = 0.
#         F[2,0] = 0.
#         F[2,1] = 0.
#         F[2,2] = 0.5 
#         F[2,3] = 0.5
#         F[3,0] = 0.
#         F[3,1] = 0.
#         F[3,2] = 0.5 * gsout 
#         F[3,3] = -0.5 * gsout 
#     else:
        
#         F[...]=0.


        
@nb.njit([(NFDTYPE,NCDTYPE,NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _f_iso(beta,eps,F):
    """computes eigenvector field matrix F of isotropic material"""
    #n = eps0[0]**0.5
    aout = sqrt(eps-beta**2)
    if np.real(aout) != 0.:
        gpout = eps/aout
        gsout = -aout
        pfact = 1/np.sqrt(POYNTING_NORM*np.abs(np.real(gpout)))
        sfact = 1/np.sqrt(POYNTING_NORM*np.abs(np.real(gsout)))
        F[0,0] = pfact
        F[0,1] = pfact
        F[0,2] = 0.
        F[0,3] = 0.
        F[1,0] = pfact * gpout 
        F[1,1] = - pfact * gpout 
        F[1,2] = 0.
        F[1,3] = 0.
        F[2,0] = 0.
        F[2,1] = 0.
        F[2,2] = sfact 
        F[2,3] = sfact
        F[3,0] = 0.
        F[3,1] = 0.
        F[3,2] = sfact * gsout 
        F[3,3] = -sfact * gsout 
    else:     
        F[...]=0.
        
@nb.njit([(NFDTYPE,NCDTYPE,NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _fi_iso(beta,eps,F):
    """computes inverse of the eigenvector field matrix F of isotropic material"""
    #n = eps0[0]**0.5
    aout = sqrt(eps-beta**2)
    if np.real(aout) != 0.:
        gpout = eps/aout
        gsout = -aout
        pfact = 1/np.sqrt(POYNTING_NORM*np.abs(np.real(gpout)))
        sfact = 1/np.sqrt(POYNTING_NORM*np.abs(np.real(gsout)))
        F[0,0] = pfact
        F[0,1] = -pfact
        F[0,2] = 0.
        F[0,3] = 0.
        F[1,0] = pfact * gpout 
        F[1,1] = pfact * gpout 
        F[1,2] = 0.
        F[2,0] = 0.
        F[2,1] = 0.
        F[2,2] = sfact 
        F[2,3] = sfact
        F[3,0] = 0.
        F[3,1] = 0.
        F[3,2] = sfact * gsout 
        F[3,3] = -sfact * gsout 
    else:     
        F[...]=0.
        

@nb.njit([NFDTYPE(NCDTYPE[:])], cache = NUMBA_CACHE)
def _poynting(field):
    """Computes poynting vector from the field vector"""
    tmp1 = (field[0].real * field[1].real + field[0].imag * field[1].imag)
    tmp2 = (field[2].real * field[3].real + field[2].imag * field[3].imag)
    return (tmp1-tmp2)*POYNTING_NORM    

@nb.njit([NCDTYPE(NCDTYPE[:])], cache = NUMBA_CACHE)
def _poynting_complex(field):
    """Computes complex poynting vector from the field vector"""
    tmp1 = field[0] * np.conj(field[1]) 
    tmp2 = field[2] * np.conj(field[3])
    return (tmp1-tmp2)*POYNTING_NORM   
            
@nb.njit([(NCDTYPE[:,:], NCDTYPE[:,:])])
def _normalize_mat(fmat, out):
    for i in range(4):
        if fmat.shape[0] == 6:
            n = np.abs(_poynting(fmat[1:-1,i]))**0.5
        else:
            n = np.abs(_poynting(fmat[:,i]))**0.5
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
            


@nb.guvectorize([(NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:])],
                 "(n),(n,n)->(n),(n,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)            
def _copy_sorted_vec(alpha,fmat, out_alpha, out_fmat):
    alpha = alpha.copy()# need to copy for inplace conversion
    fmat = fmat.copy()# need to copy for inplace conversion
    _copy_sorted(alpha,fmat, out_alpha, out_fmat)
                    

        

@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(l),(),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _b_vec(beta,phi,rv,eps,dummy,F):
    if dummy.shape[0] == 6:
        FULL_MATRIX = True # output a 6x4 matrix
    else:
        FULL_MATRIX = False 

    _f_iso(beta[0],eps[0],F)
    
    if FULL_MATRIX:
        e0 = 0. #eps_zx/eps_zz
        e1 = -beta[0]/eps[0] #beta/eps_zz
        e2 = 0. #eps_zy/eps_zz
    
    # performs F = F@R^T
    _dotjr2(F,rv,F)

    if FULL_MATRIX:
        
        F00 = beta[0]*F[2,0]
        F01 = beta[0]*F[2,1]
        F02 = beta[0]*F[2,2]
        F03 = beta[0]*F[2,3]
        F50 = e0 * F[0,0] + e1 * F[1,0] + e2 * F[2,0]
        F51 = e0 * F[0,1] + e1 * F[1,1] + e2 * F[2,1]
        F52 = e0 * F[0,2] + e1 * F[1,2] + e2 * F[2,2]
        F53 = e0 * F[0,3] + e1 * F[1,3] + e2 * F[2,3]
    
    # performs F = R'@F
    _dotr2m(rv,F,F)
    
    if FULL_MATRIX:
        #reorder and fill
        F[5,0] = F50
        F[5,1] = F51
        F[5,2] = F52
        F[5,3] = F53
        
        F[4] = F[3]
        F[3] = F[2]
        F[2] = F[1]
        F[1] = F[0]
            
        F[0,0] = F00
        F[0,1] = F01
        F[0,2] = F02
        F[0,3] = F03  
        
            
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(m),(),(m,n)->(n,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _f_iso_vec(beta,phi,rv,eps,dummy,F):
    _f_iso(beta[0],eps[0],F)
    _dotr2m(rv,F,F)
    
@nb.guvectorize([(NUDTYPE[:],NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(),(m),(l),(k),(m,n)->(n),(n,n),(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _alphafhe_vec(case,beta,phi,rv,epsv,epsa,dummy,alpha,F,HE):
    """eigenvalue solver. Depending on the material parameter
    we choose isotropic, uniaxial  or a biaxial solver.
    
    Becaue the auxiliary matrix is written in the rotated frame (in the plane of incidence with phi = 0)
    We need to rotate the computed vectors using _dotr2m 
    """
    
    CASE = case[0]
    
    #F is a 4x4 matrix... we can use 3x3 part for Rotation matrix and F[3] for eps  temporary data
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
           
    R = F.real

    #isotropic case
    if CASE == 1:
        e0 = 0. #eps_zx/eps_zz
        e1 = -beta[0]/epsv[2] #beta/eps_zz
        e2 = 0. #eps_zy/eps_zz
        #_alphaf_iso(beta[0],epsv,alpha,F)
    #uniaxial
    elif CASE == 2:
        eps = np.empty((6,),epsv.dtype)
        _calc_rotations_uniaxial(phi[0],epsa,R) #store rotation matrix in Fi.real[0:3,0:3]
        _rotate_diagonal_tensor(R,epsv,eps)
        _alphaf_uniaxial(beta[0],epsv,R,alpha,F)
        e0 = -eps[4]/eps[2] #eps_zx/eps_zz
        e1 = -beta[0]/eps[2] #beta/eps_zz
        e2 = -eps[5]/eps[2] #eps_zy/eps_zz
    else:#biaxial case or 6-component
        eps = np.empty((6,),epsv.dtype)
        #eps = F.ravel()#reuse F memory (eps is length 6 1D array)
        _calc_rotations(phi[0],epsa,R) #store rotation matrix in Fi.real[0:3,0:3]
        if CASE == 3:
            _rotate_diagonal_tensor(R,epsv,eps)
        else: #CASE 0, we must rotate full 6-component tensor
            assert len(epsv) >= 6
            _rotate_tensor(R,epsv,eps)
        e0 = -eps[4]/eps[2] #eps_zx/eps_zz
        e1 = -beta[0]/eps[2] #beta/eps_zz
        e2 = -eps[5]/eps[2] #eps_zy/eps_zz
        _auxiliary_matrix_eps(beta[0],eps,F) #calculate Lm matrix and put it to F
        alpha0,F0 = np.linalg.eig(F[0:4])
        _copy_sorted(alpha0,F0,alpha,F)#copy data and sort it
    
    _dotr2m(rv,F,F)
        
    e0 = -eps[4]/eps[2] #eps_zx/eps_zz
    e1 = -beta[0]/eps[2] #eps_zx/eps_zz
    e2 = -eps[5]/eps[2] #eps_zy/eps_zz
    
    HE[0,0] = -beta[0] * rv[1]
    HE[0,1] = 0
    HE[0,2] = beta[0] * rv[0]
    HE[0,3] = 0
    
    HE[1,0] = e0 * rv[0] - e2 * rv[1]
    HE[1,1] = e1* rv[0]
    HE[1,2] = e0 * rv[1] + e2 * rv[0]
    HE[1,3] = -e1* rv[1]
    
        
@nb.guvectorize([(NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])],
                 "(),(),(m),(l),(k),(m,n)->(m,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _he_vec(beta,phi,rv,epsv,epsa,dummy,out):
    """eigenvalue solver. Depending on the material parameter
    we choose isotropic, uniaxial  or a biaxial solver.
    
    Becaue the auxiliary matrix is written in the rotated frame (in the plane of incidence with phi = 0)
    We need to rotate the computed vectors using _dotr2m 
    """
    R = np.empty(shape = (3,3), dtype = rv.dtype)
    
    if len(epsv) == 6 and (epsv[3] != 0 or epsv[4] != 0 or epsv[5] != 0):
        # in case we use 6 component tensor, and at least one offdiagonal is not zero
        # we must treat the sample as a biaxial
        CASE = 0 # biaxial with off-diag epsilon
    elif (epsv[0] == epsv[1]):
        if epsv[1]==epsv[2]:
            CASE = 1 #isotropic
        else:
            CASE = 2 #uniaxial
    else:
        CASE = 3 #biaxial with diagonal eps
                    
    #isotropic or uniaxial case
    if CASE == 1 or CASE == 2:
        _calc_rotations_uniaxial(phi[0],epsa,R) #store rotation matrix in Fi.real[0:3,0:3]
    else:#biaxial case or 6-component
        _calc_rotations(phi[0],epsa,R)
        
    eps = out.ravel() #reuse F memory (eps is length 6 1D array)

    if CASE == 0: #CASE 0, we must rotate full 6-component tensor
        _rotate_tensor(R,epsv,eps)
    else: 
        _rotate_diagonal_tensor(R,epsv,eps)
        
    e0 = -eps[4]/eps[2] #eps_zx/eps_zz
    e1 = -beta[0]/eps[2] #eps_zx/eps_zz
    e2 = -eps[5]/eps[2] #eps_zy/eps_zz
    
    out[0,0] = -beta[0] * rv[1]
    out[0,1] = 0
    out[0,2] = beta[0] * rv[0]
    out[0,3] = 0
    
    out[1,0] = e0 * rv[0] - e2 * rv[1]
    out[1,1] = e1* rv[0]
    out[1,2] = e0 * rv[1] + e2 * rv[0]
    out[1,3] = -e1* rv[1]
        
        
#dummy arrays for gufuncs    
_dummy_array = np.empty((4,),CDTYPE)
_dummy_array4 = _dummy_array
_dummy_array6 = np.empty((6,),CDTYPE)
_dummy_array64 = np.empty((6,4),CDTYPE)
_dummy_array62 = np.empty((6,2),CDTYPE)
_dummy_array44 = np.empty((4,4),CDTYPE)
_dummy_array42 = np.empty((4,4),CDTYPE)
_dummy_array24 = np.empty((2,4),CDTYPE)
_dummy_array22 = np.empty((2,2),CDTYPE)

#_dummy_array2 = np.empty((9,),CDTYPE)
_dummy_EH = np.empty((2,),CDTYPE)

    
_alphaf_vec = _epsilon_eigensystem_vec

def _alphaf(beta,phi,epsv,epsa,out = None):
    rv = rotation_vector2(phi) 
    return _alphaf_vec(beta,phi,rv,epsv,epsa,_dummy_array, out = out)

def _default_beta_phi(beta, phi):
    """Checks the validity of beta, phi arguments and sets default values if needed"""
    beta = np.asarray(beta, FDTYPE) if beta is not None else np.asarray(0., FDTYPE)
    phi = np.asarray(phi, FDTYPE) if phi is not None else np.asarray(0., FDTYPE)
    return beta, phi

def _default_epsilon_angles(epsv, epsa):
    """Checks the validity of epsv, epsa arguments and sets default values if needed"""
    epsv = np.asarray(epsv, CDTYPE) if epsv is not None else np.asarray((1.,1.,1.,0,0,0), CDTYPE)
    epsa = np.asarray(epsa, FDTYPE) if epsa is not None else np.asarray((0.,0.,0.), FDTYPE)
    assert epsv.shape[-1] >= 3
    assert epsa.shape[-1] >= 3
    return epsv, epsa


def _default_angles(angles):
    """Checks the validity of epsv, epsa arguments and sets default values if needed"""
    angles = np.asarray(angles, FDTYPE) if angles is not None else np.asarray((0.,0.,0.), FDTYPE)
    assert angles.shape[-1] >= 3
    return angles


def _default_epsv_epsa(epsv, epsa):
    """Checks the validity of epsv, epsa arguments and sets default values if needed"""
    epsv = np.asarray(epsv, CDTYPE) if epsv is not None else np.asarray((1.,1.,1.), CDTYPE)
    epsa = np.asarray(epsa, FDTYPE) if epsa is not None else np.asarray((0.,0.,0.), FDTYPE)
    assert epsv.shape[-1] >= 3
    assert epsa.shape[-1] >= 3
    return epsv, epsa

def _default_eps_iso(eps):
    eps = np.asarray(eps, CDTYPE) if eps is not None else np.asarray(1., CDTYPE)
    #epsv[-1] = epsv[-1].mean()
    return eps
    

def _default_epsilon(epsilon):
    """Checks the validity of epsilon argument and sets default values if needed"""
    epsilon = np.asarray(epsilon, CDTYPE) if epsilon is not None else np.asarray((1.,1.,1.,0.,0.,0.), CDTYPE)
    assert epsilon.shape[-1] >= 6
    return epsilon

def _as_field_vec(fvec):
    """converts input to valid field vector"""
    fvec = np.asarray(fvec, dtype = CDTYPE)
    assert fvec.shape[-1] == 4
    return fvec

# user functions
#---------------

FORCEPSV = {'factor' : 1} 


def _eig(m, normalize = False):
    """same as np.linalg.eig. For 4x4 matrix it also performs pynting vector 
    eigenvector sorting. Optionally, normalizes the vectors to unit intensity"""
    alpha,F = np.linalg.eig(m)
    if F.shape[-2] == 4:
        alpha,F = _copy_sorted_vec(alpha,F,out = (alpha,F))
        if normalize == True:
            F = normalize_f(F,out = F)
        return alpha, F
    else:
        return alpha, F
    
    


# def field6_eig(epsilon = None, angles = None, beta = None, phi = None,  normalize = True, flavor = "m", out = None):
#     """Computes alpha and field arrays (eigen values and eigen vectors arrays).
    
#     Broadcasting rules apply.
    
#     Parameters
#     ----------
#     beta : float, optional
#         The beta parameter of the field (defaults to 0.)
#     phi : float, optional
#         The phi parameter of the field (defaults to 0.)
#     epsilon : (...,3) array or (..., 6) array, optional
#         Dielectric tensor eigenvalues array (defaults to unity), or full dielectric
#         tensor array (diagonal and off-diagonal values)
#     angles : (...,3) array, optional
#         Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)) for 
#         rotation of the epsilon tensor to laboratory frame.
#     out : (ndarray,ndarray), optional
#         Output arrays.
       
#     Returns
#     -------
#     alpha, fieldmat: (ndarray, ndarray)
#         Eigen values and eigen vectors arrays. 
#     """
    
#     beta, phi = _default_beta_phi(beta,phi)
#     epsv, epsa = _default_epsv_epsa(epsilon, angles)
#     rv = rotation_vector2(phi)
#     case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[FIELD_EIGENSYSTEM_METHOD]
#     flavor = str(flavor)
#     if flavor not in ("m","f"):
#         if out is not None:
#             raise ValueError(f"The 'out' argument is not supported for flavor {flavor}")
    
#     if flavor.startswith("m"):
#         if out is not None:
#             out = _alphaf6_vec(case,beta,phi,rv,epsv,epsa,_dummy_array44, out = out)
#         else:
#             out = _alphaf6_vec(case,beta,phi,rv,epsv,epsa,_dummy_array44)
#     else:
#         if out is not None:
#             out = _alphaf6_vec(case,beta,phi,rv,epsv,epsa,_dummy_array64, out = out)
#         else:
#             out = _alphaf6_vec(case,beta,phi,rv,epsv,epsa,_dummy_array64)
#         if flavor.startswith("z"):
#             # takes first and last row
#             out = out[0],out[0][...,0::5,:]
        
#     if flavor in ("m+","f+","z+"):
#         out = out[0],out[1][...,:,::2]
#     elif flavor == ("m-","f-","z-"):
#         out = out[0],out[1][...,:,1::2] 
#     elif flavor not in ("m","f","z"):
#         raise ValueError(f"Unknown matrix flavor: {flavor}")
    
#     if normalize:
#         normalize_f(out[1],out[1])
#     return out

def he_eig(epsilon = None, angles = None, beta = None, phi = None,  normalize = False,  out = None):
    """Same as field_eigensystem, but returns also a result of hzez_mat"""
    beta, phi = _default_beta_phi(beta,phi)
    epsv, epsa = _default_epsv_epsa(epsilon, angles)
    rv = rotation_vector2(phi)  
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[FIELD_EIGENSYSTEM_METHOD]
    if out is None:
        out = _alphafhe_vec(case, beta,phi,rv,epsv,epsa,_dummy_array24)
    else:
        out = _alphafhe_vec(case, beta,phi,rv,epsv,epsa,_dummy_array24, out = out)
        
    if normalize:
        normalize_f(out[1],out[1])
    return out

# def field_eigensystemi(epsilon = None, angles = None, beta=None, phi=None, normalize = False, out = None):
#     """Computes alpha and field arrays (eigen values and eigen vectors arrays)
#     and inverse of the field array. See also :func:`field_eigensystem` 
    
#     Broadcasting rules apply.
    
#     Parameters
#     ----------
#     beta : float, optional
#         The beta parameter of the field (defaults to 0.)
#     phi : float, optional
#         The phi parameter of the field (defaults to 0.)
#     epsilon : (...,3) array or (..., 6) array, optional
#         Dielectric tensor eigenvalues array (defaults to unity), or full dielectric
#         tensor array (diagonal and off-diagonal values)
#     angles : (...,3) array, optional
#         Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
#     out : (ndarray,ndarray,ndarray), optional
#         Output arrays.
       
#     Returns
#     -------
#     alpha, field, ifield  : (ndarray, ndarray, ndarray)
#         Eigen values and eigen vectors arrays and its inverse
     
#     Examples    
#     --------
    
#     This is equivalent to
    
#     >>> alpha,field = alphaf(0,0, [2,2,2], [0.,0.,0.])
#     >>> ifield = inv(field)
#     """
#     if out is not None:
#         a,f,fi = out
#         field_eigensystem(epsilon,angles,beta, phi, out = (a,f), normalize = normalize)
#         inv(f,fi)
#     else:
#         a,f = field_eigensystem(epsilon,angles, beta, phi, normalize = normalize)
#         fi = inv(f)
#     return a,f,fi

# # for backward compatibility
# def alphaf(beta = None, phi = None, epsv = None, epsa = None, out = None):
#     deprecation("Deprecated, use field_eigensystem instead.")
#     return field_eigensystem(epsv,epsa,beta,phi, out = out)

# def alphaffi(beta = None, phi = None, epsv = None, epsa = None, out = None):
#     deprecation("Deprecated, use field_eigensystem instead.")
#     return field_eigensystemi(epsv,epsa,beta,phi, out = out)

def field_mat(epsilon = None, angles = None, beta = None, phi = None, normalize = True, **kwargs):
    """Computes field arrays ( eigen vectors arrays).
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    epsilon : (...,3) array or (..., 6) array, optional
        Dielectric tensor eigenvalues array (defaults to unity), or full dielectric
        tensor array (diagonal and off-diagonal values)
    angles : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
       
    Returns
    -------
    F : ndarray
        Eigen vectors arrays. 
    """
    alpha, f = field_eigensystem(epsilon,angles,beta, phi, normalize = normalize)
    return f


def field_iso_mat(eps = None, beta = None, phi = None, out = None):
    beta, phi = _default_beta_phi(beta,phi)
    eps = _default_eps_iso(eps)    
    rv = rotation_vector2(phi) 
    out = _f_iso_vec(beta,phi,rv,eps,_dummy_array24, out = out)
    return out    

def beam_mat(eps = None, beta = None, phi = None, flavor = "m", out = None):
    """Computes the beam matrix B.
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    eps : float, optional
        Isotropic dielectric tensor eigenvalue (defaults to unity)
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    flavor : str, optional
        Specifies ouptut space flavor. Can be one of 'm','m+','m-','f','f+','f-',
        'z','z+','z-'. (defaults to 'm')
    out : ndarray, optional
        The ouptut array. Can only be specified for 'm' and 'f' flavors.

    Returns
    -------
    B : ndarray
        The beam matrix.
    """
    beta, phi = _default_beta_phi(beta,phi)
    eps = _default_eps_iso(eps)
    rv = rotation_vector2(phi) 
    flavor = str(flavor)
    if flavor not in ("m","f"):
        if out is not None:
            raise ValueError(f"The 'out' argument is not supported for flavor {flavor}")
    
    if flavor == "m":
        out = _b_vec(beta,phi,rv,eps,_dummy_array44, out = out)
    elif flavor == "f": 
        out = _b_vec(beta,phi,rv,eps,_dummy_array64, out = out)
    elif flavor == "m+":
        out = _b_vec(beta,phi,rv,eps,_dummy_array44)[...,:,::2]
    elif flavor == "m-":
        out = _b_vec(beta,phi,rv,eps,_dummy_array44)[...,:,1::2] 
    elif flavor == "f+":
        out = _b_vec(beta,phi,rv,eps,_dummy_array64)[...,:,::2]
    elif flavor == "f-":
        out = _b_vec(beta,phi,rv,eps,_dummy_array64)[...,:,1::2] 
    elif flavor == "z+":
        out = _b_vec(beta,phi,rv,eps,_dummy_array64)[...,::5,::2]
    elif flavor == "z-":
        out = _b_vec(beta,phi,rv,eps,_dummy_array64)[...,::5,1::2]  
    elif flavor == "z":
        out = _b_vec(beta,phi,rv,eps,_dummy_array64)[...,::5,:]          
    else:
        raise ValueError(f"Unknown matrix flavor: {flavor}")
    return out

def refraction_mat(eps = None,beta = None,phi = None, invert = False, out = None):
    if invert == False:
        F0 = field_iso_mat(1.,0.,phi,out = out)
        F1 =  field_iso_mat(eps,beta,phi)
        F0i = inv(F0, out = F0)
        return dotmm(F1,F0i, out = F0i)
    else:
        F0 = field_iso_mat(1.,0.,phi)
        F1 =  field_iso_mat(eps,beta,phi, out = out)
        F1i = inv(F1, out = F1)
        return dotmm(F0,F1i, out = F1i)        
    
def fmat(beta = None, phi = None, epsv = None, epsa = None):
    deprecation("Please use field_mat instead")
    return field_mat(epsv,epsa,beta,phi)

#alias  for bacward compatibility
f = fmat


def alphaE(beta = None,phi = None,epsv = None,epsa = None, mode = +1, normalize_fmat = False, out = None):
    """Computes E-field eigenvalue and eigenvector matrix for the 2x2 formulation.
    
    Broadcasting rules apply to all arguments, except `mode`.
    
    Parameters
    ----------
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    normalize_fmat : bool
        Whether to normalize field matrix prior to converting to E matrix
    out : (ndarray,ndarray), optional
        Output arrays where results are written.
        
    Returns
    -------
    alpha, field : (ndarray, ndarray)
        Eigen values and eigen vectors arrays.
    
    """
    mode = _mode_to_int(mode)
    alpha,f = field_eigensystem(epsv,epsa, beta, phi)
    if normalize_fmat == True:
        normalize_f(f,f)
    e = E_mat(f,mode = mode, copy = False)
    if mode == 1:
        alpha = alpha[...,::2]
    else:
        alpha = alpha[...,1::2]
    if out is not None:
        out[0][...] = alpha
        out[1][...] = e
    else:
        out = alpha.copy(), e.copy()
    return out

def alphaEEi(beta = None, phi = None, epsv = None, epsa = None, mode = +1, normalize_fmat = False, out = None):
    """Computes E-field eigenvalue and eigenvector matrix and inverse of the 
    eigenvector array for the 2x2 formulation. See also :func:`alphaE` 
    
    Broadcasting rules apply to all arguments, except `mode`.
    
    Parameters
    ----------
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    normalize_fmat : bool
        Whether to normalize field matrice prior to converting to E matrix
    out : (ndarray,ndarray,ndarray), optional
        Output arrays where results are written.

    Returns
    -------
    alpha, field, ifield : (ndarray, ndarray, ndarray)
        Eigen values and eigen vectors arrays and its inverse
    """
    mode = _mode_to_int(mode)
    if out is None:
        alpha,E = alphaE(beta,phi,epsv,epsa, mode = mode, normalize_fmat = normalize_fmat)
        return alpha, E, inv(E)
    else:
        alpha, E, Ei = out
        alpha, E = alphaE(beta,phi,epsv,epsa, mode = mode, normalize_fmat = normalize_fmat, out = (alpha, E))
        Ei = inv(E,out = Ei)
        return alpha, E, Ei 


@nb.vectorize([NCDTYPE(NCDTYPE,NFDTYPE)],
    target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)       
def _phase_mat_vec(alpha,kd):
    return np.exp(NCDTYPE(1j)*kd*alpha)

def _phasem(alpha,kd,out = None):
    kd = np.asarray(kd,FDTYPE)[...,None]
    out = _phase_mat_vec(alpha,kd,out)
    #if out.shape[-1] == 4:
    #    out[...,1::2]=0.
    return out

#to make autoapi happy...    
def phasem(*args,**kwargs):
    return _phasem(*args,**kwargs)
    

DELETEME = {1: 0., -1 : 0.}

def phase_mat(alpha, kd, mode = None,  out = None):
    """Computes a 4x4 or 2x2 diagonal matrix from eigenvalue matrix alpha 
    and wavenumber. 
    
    The output is a diagonal, that is, a vector of length 2 or 4, depending on
    the input alpha array.
    
    Broadcasting rules apply to all arguments, except `mode`.
    
    Parameters
    ----------
    alpha : array
        The eigenvalue alpha array of shape (...,4) or (...,2).
    kd : float
        The kd phase value (layer thickness times wavenumber in vacuum).
    mode : int, optional
        If specified, converts the phase matrix to 2x2, taking either forward 
        propagating mode (+1), or negative propagating mode (-1).
    out : ndarray, optional
        Output array where results are written.
        
    Returns
    -------
    diag : array
        Phase diagonal matrix of shape (...,4) or (...,2).
    """
    mode = _mode_to_int_or_none(mode)
    alpha = np.asarray(alpha)
    
    if mode is not None:
        if alpha.shape[-1] != 4:
            raise ValueError("alpha array must be a 4-vector if mode is set.")
    
    kd = np.asarray(kd, dtype = FDTYPE)
    if out is None:
        if mode is None:
            b = np.broadcast(alpha,kd[...,None])
        else:
            b = np.broadcast(alpha[...,::2],kd[...,None])
        out = np.empty(b.shape, dtype = CDTYPE)
        
   # alpha = alpha.copy()
    
    #alpha[...,1::2] -= 1j*DELETEME[-1]
    #alpha[...,::2] += 1j*DELETEME[+1]
    
    if mode == +1:
        phasem(alpha[...,::2],kd, out = out)
    elif mode == -1:
        phasem(alpha[...,1::2],kd,out = out)
    elif mode is None:
        out = phasem(alpha,kd, out = out) 
    else:
        raise ValueError("Unknown propagation mode.")
    # if DELETEME[-1] != 0:  
    #     out[...,1::2] *= DELETEME[-1]
    # if DELETEME[1] != 0:  
    #     out[...,::2] *= DELETEME[1]       
    return out 

def fvec2hevec(field, epsilon = None, angles = None, beta = None, phi = None, out = None):
    """Converts input field4 (Ex, Hy, Ey, Hx) vector to a field6 vector (Hz, Ex, Hy, Ey, Hx, Ez)"""
    epsilon,angles = _default_epsv_epsa(epsilon, angles)
    beta, phi = _default_beta_phi(beta, phi)
    rv = rotation_vector2(-phi)
    
    return _field6(field, beta, phi, rv, epsilon,angles, _dummy_array6, out)

def hevec(fvec, hzez = None):
    if hzez is None:
        hzez = hzez_mat()
    if fvec.shape[-1] != 6:
        out = np.empty(fvec.shape[:-1] + (6,), dtype = fvec.dtype)
        out[...,1:-1] = fvec
    else:
        out = fvec
    dotmv(hzez, out[...,1:-1], out[...,0::5])
    return out

def hevec2fvec(field, copy = False):
    """Returns a view of the field4 array form the field6 array"""
    field = np.asarray(field)
    if field.shape[-1] != 6:
        raise ValueError("Not a valid field6 array")
    out = field[...,1::-1]
    return out.copy() if copy == True else out

def Evec(fvec, copy = False):
    """Returns a view of the E field part of the total field"""
    fvec = np.asarray(fvec)
    if fvec.shape[-1] == 4:
        out = fvec[...,::2]
    elif fvec.shape[-1] == 6:
        out = fvec[...,1::2]
    else:
        raise ValueError("Invalid field shape")
        
    return out.copy() if copy == True else out
    
def Hvec(fvec, copy = False):
    """Returns a view of the H field part of the total field"""
    fvec = np.asarray(fvec)
    if fvec.shape[-1] == 4:
        out = fvec[...,-1::-2]
    elif fvec.shape[-1] == 6:
        out = fvec[...,-2::-2]
    else:
        raise ValueError("Invalid field shape")
        
    return out.copy() if copy == True else out        
        

def iphase_mat(alpha, kd, cfact = 0.1, mode = +1,  out = None):
    """Computes incoherent 4x4 phase matrix from eigenvalue matrix alpha and wavenumber"""
    mode = _mode_to_int(mode)
    if mode == +1:
        np.add(alpha[...,1::2],alpha[...,1::2].real*2*1j*cfact, out = alpha[...,1::2])
    else:
        np.add(alpha[...,::2],-alpha[...,::2].real*2*1j*cfact, out = alpha[...,::2])
    return phase_mat(alpha, kd, mode = None, out = out)


@nb.guvectorize([(NCDTYPE[:], NFDTYPE[:])],
                    "(n)->()", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)       
def poynting(fvec, out):
    """Calculates a z-component of the poynting vector from the field vector
    
    Parameters
    ----------
    fvec : (...,4,4) array
        Field matrix array.
    out : ndarray, optional
        Output array where results are written.
        
    Results
    -------
    poynting : array
        The z component of the poynting vector.
    """
    assert fvec.shape[0] == 4
    out[0] = _poynting(fvec)

def fmat2poynting(fmat, out = None):
    """Calculates poynting vectors (z component) from the field matrix.
    
    Parameters
    ----------
    fmat : (...,4,4) array
        Field matrix array.
    out : ndarray, optional
        Output array where results are written.
        
    Returns
    -------
    vec : (...,4) array
        Fmat's columns poynting vector z component.
    """
    axes = list(range(fmat.ndim))
    n = axes.pop(-2)
    axes.append(n)
    fmat = fmat.transpose(*axes)
    return poynting(fmat, out = out)

# @nb.guvectorize([(NCDTYPE[:,:], NCDTYPE[:,:])],
#                     "(n,n)->(n,n)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)       
# def normalize_mat(fmat, out):
#     """Normalizes columns of field matrix so that fmat2poytning of the resulted
#     matrix returns ones
    
#     Parameters
#     ----------
#     fmat : (...,4,4) array
#         Field matrix array.
#     out : ndarray, optional
#         Output array where results are written.
#     """
#     assert fmat.shape[0] == 4 and fmat.shape[1] == 4 
#     for i in range(4):
#         n = np.abs(_poynting(fmat[:,i]))**0.5
#         if n == 0.:
#             n = 0.
#         else:
#             n = 1./n
#         out[0,i] = fmat[0,i] * n 
#         out[1,i] = fmat[1,i] * n
#         out[2,i] = fmat[2,i] * n
#         out[3,i] = fmat[3,i] * n





@nb.guvectorize([(NCDTYPE[:,:], NCDTYPE[:,:])],
                    "(m,n)->(m,n)", #target = NUMBA_TARGET, 
                    cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)       
def normalize_field_matrix(fmat, out):
    """Normalizes columns of field matrix so that fmat2poytning of the resulted
    matrix returns ones
    
    Parameters
    ----------
    fmat : (...,4,4) array
        Field matrix array.
    out : ndarray, optional
        Output array where results are written.
    """
    assert fmat.shape[0] in (6,4) and fmat.shape[1] == 4 
    _normalize_mat(fmat, out)

normalize_f = normalize_field_matrix

def intensity(fvec,out = None):
    """Calculates absolute value of the z-component of the poynting vector
    
    Parameters
    ----------
    fvec : (...,4) array
        Field vector array.
    out : ndarray, optional
        Output array where results are written.    
    """
    fvec = _as_field_vec(fvec)
    p = poynting(fvec)
    return np.abs(p)

def projection_mat(fmat, fmati = None, mode = +1, out = None):
    """Calculates projection matrix from the given field matrix. By multiplying
    the field with this matrix you obtain only the forward (mode = +1) or
    backward (mode = -1) propagating field,
    
    Parameters
    ----------

    fmat : (...,4,4) array
        Field matrix array.
    fmati : (...,4,4)
        The inverse of the field matrix. If not provided it is computed from `fmat`.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.   
    
    """
    mode = _mode_to_int(mode)
    if fmati is None:
        fmati = inv(fmat)
    diag = np.zeros(fmat.shape[:-1],fmat.dtype)
    if mode == 1:
        diag[...,0::2] = 1.
    else:
        diag[...,1::2] = 1.   
    return dotmdm(fmat,diag,fmati, out)   

# def interface_transmission_mat(fmatin = None, fmatout = None, mode = +1, out = None):
#     if mode == +1:
#         fmatini = inv(fmatin)
#         #stsem matrix for transfering output field to input field
#         smat = system_mat(fmatini = fmatini, fmatout = fmatout, transfer = "backward")
#         tmat = np.zeros_like(smat)
#         tmat[...,0::2,0::2] = inv(smat[...,0::2,0::2])
#         return dotmm(fmatout,dotmm(tmat,fmatini))
#     else:
#         fmatouti = inv(fmatout)
#         smat = system_mat(fmatin = fmatin, fmatouti = fmatouti, transfer = "forward")
#         tmat = np.zeros_like(smat)
#         tmat[...,1::2,1::2]  = inv(smat[...,1::2,1::2])
#         return dotmm(fmatin,dotmm(tmat,fmatouti))

def field_transmission_mat(rmat, fmatin = None, fmatout = None, mode = +1):
    mode = _mode_to_int(mode)
    if mode == +1:
        fmatini = inv(fmatin)
        tmat = np.zeros_like(rmat) 
        tmat[0::2,0::2] = rmat[0::2,0::2]
        return dotmm(fmatout,dotmm(tmat,fmatini))
    else:
        fmatouti = inv(fmatout)
        tmat = np.zeros_like(rmat)
        tmat[...,1::2,1::2]  = rmat[1::2,1::2]
        return dotmm(fmatin,dotmm(tmat,fmatouti))       

def field_reflection_mat(rmat, fmatin = None, fmatout = None, mode = +1):
    mode = _mode_to_int(mode)
    if mode == +1:
        fmatini = inv(fmatin)
        tmat = np.zeros_like(rmat) 
        tmat[1::2,0::2] = rmat[1::2,0::2]
        return dotmm(fmatin,dotmm(tmat,fmatini))
    else:
        fmatouti = inv(fmatout)
        tmat = np.zeros_like(rmat)
        tmat[...,0::2,1::2]  = rmat[0::2,1::2]
        return dotmm(fmatout,dotmm(tmat,fmatouti))  


def project(fvec, fmat, fmati = None, mode = +1, out = None):
    """Projects field vector using the given field matrix. By multiplying
    the field with the projection matrix you obtain only the forward (mode = +1) or
    backward (mode = -1) propagating field
    
    Parameters
    ----------
    fvec : (...,4) array
        INput field vector
    fmat : (...,4,4) array
        Field matrix array.
    fmati : (...,4,4)
        The inverse of the field matrix. If not provided it is computed from `fmat`.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.   
    """
    pmat = projection_mat(fmat, fmati = fmati, mode = mode)
    return dotmv(pmat,fvec, out = out)

def EHz(fvec, beta = None, phi = None, epsv = None, epsa = None, out = None):
    """Constructs the z component of the electric and magnetic fields.
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    fvec : (...,4,4) array
        Field matrix array.
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    out : (ndarray,ndarray), optional
        Output arrays where results are written.
        
    Returns
    -------
    EHz : ndarray
        EHz array of shape (...,2)
    """
    fvec = _as_field_vec(fvec)
    beta, phi = _default_beta_phi(beta, phi)
    epsv,epsa = _default_epsv_epsa(epsv, epsa)
    rv = rotation_vector2(-phi)
    
    return _EHz(fvec,beta,phi,rv, epsv,epsa,_dummy_EH,out)


    
@nb.guvectorize([(NCDTYPE[:],NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:])],
                 "(n),(),(),(m),(l),(k),(o)->(o)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _EHz(fvec, beta,phi,rv,epsv,epsa,dummy,out):
    eps = np.empty(shape = (6,), dtype = epsv.dtype)
    R = np.empty(shape = (3,3), dtype = rv.dtype)
    frot = np.empty_like(fvec)
    _dotr2v(rv,fvec,frot)
    
    _calc_rotations_uniaxial(phi[0],epsa,R)
    _rotate_diagonal_tensor(R,epsv,eps)
    out[0] = - (eps[4]*frot[0] + eps[5]*frot[2] + beta[0] * frot[1]) / eps[2]
    out[1] = beta[0] * frot[2]



@nb.guvectorize([(NCDTYPE[:],NFDTYPE[:],NFDTYPE[:],NFDTYPE[:],NCDTYPE[:],NFDTYPE[:],NCDTYPE[:],NCDTYPE[:])],
                 "(n),(),(),(m),(l),(k),(o)->(o)", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _field6(fvec, beta,phi,rv,epsv,epsa,dummy,out):
    """Converts field4 to field6"""
    if len(epsv) == 6 and (epsv[3] != 0 or epsv[4] != 0 or epsv[5] != 0):
        # in case we use 6 component tensor, and at least one offdiagonal is not zero
        # we must treat the sample as a biaxial
        CASE = 0 # biaxial with off-diag epsilon
    elif (epsv[0] == epsv[1]):
        if epsv[1]==epsv[2]:
            CASE = 1 #isotropic
        else:
            CASE = 2 #uniaxial
    else:
        CASE = 3 #biaxial with diagonal eps
    
    eps = np.empty(shape = (6,), dtype = epsv.dtype)
    R = np.empty(shape = (3,3), dtype = rv.dtype)
    frot = np.empty_like(fvec)
    _dotr2v(rv,fvec,frot)
    if CASE == 1 or CASE == 2:
        _calc_rotations_uniaxial(phi[0],epsa,R)
    else:
        _calc_rotations(phi[0],epsa,R)
    if CASE == 0:
        _rotate_tensor(R,epsv,eps)
    else:  
        _rotate_diagonal_tensor(R,epsv,eps)
    out[0] = beta[0] * frot[2]
    out[1] = fvec[0]
    out[2] = fvec[1]
    out[3] = fvec[2]
    out[4] = fvec[3]   
    out[5] = - (eps[4]*frot[0] + eps[5]*frot[2] + beta[0] * frot[1]) / eps[2]



def T_mat(fmatin, fmatout, fmatini = None, fmatouti = None, mode = +1):
    """Computes amplitude interface transmittance matrix.
    
    Parameters
    ----------
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    fmatouti : (...,4,4) array, optional
        Inverse of the output field matrix array. If not provided, it is computed
        from `fmatout`.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    """
    mode = _mode_to_int(mode)
    if fmatini is None:
        fmatini = inv(fmatin)
    if fmatouti is None:
        fmatouti = inv(fmatout)
    Sf = dotmm(fmatini,fmatout)
    Sb = dotmm(fmatouti,fmatin)
    out = np.zeros_like(Sf)
    if mode == +1:
        out[...,::2,::2] = inv(Sf[...,::2,::2])
        out[...,1::2,1::2] = Sb[...,1::2,1::2]
        return out
    else:
        out[...,1::2,1::2] = inv(Sf[...,1::2,1::2])
        out[...,::2,::2] = (Sb[...,::2,::2])
        return out
   
def S_mat(fmatin, fmatout, fmatini = None, overwrite_fmatin = False, mode = +1):
    """Computes the S matrix.
    
    Parameters
    ----------
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    fmatouti : (...,4,4) array, optional
        Inverse of the output field matrix array. If not provided, it is computed
        from `fmatout`.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    """
    mode = _mode_to_int(mode)
    if overwrite_fmatin == True:
        out = fmatin
    else:
        out = None
    if fmatini is None:
        fmatini = inv(fmatin, out = out)
    S = dotmm(fmatini,fmatout, out = out)
    if mode == +1:
        return S[...,::2,::2],S[...,1::2,0::2]
    else:
        return S[...,1::2,1::2],S[...,0::2,1::2]


# def transmission_mat(fmatin, fmatout, fmatini = None, mode = +1,out = None):
#     """Computes the transmission matrix.
    
#     Parameters
#     ----------
#     fmatin : (...,4,4) array
#         Input field matrix array.
#     fmatout : (...,4,4) array
#         Output field matrix array.
#     fmatini : (...,4,4) array
#         Inverse of the input field matrix array.
#     fmatouti : (...,4,4) array, optional
#         Inverse of the output field matrix array. If not provided, it is computed
#         from `fmatout`.
#     mode : int
#         Either +1, for forward propagating mode, or -1 for negative propagating mode.
#     out : ndarray, optional
#         Output array where results are written.
#     """
#     mode = _mode_to_int(mode)
#     A,B = S_mat(fmatin, fmatout, fmatini = fmatini, mode = mode)
#     if mode == +1:
#         A1 = fmatin[...,::2,::2]
#         A2 = fmatout[...,::2,::2]
#     else:
#         A1 = fmatin[...,1::2,1::2]
#         A2 = fmatout[...,1::2,1::2]      
#     Ai = inv(A, out = out)
#     A1i = inv(A1)
#     return dotmm(dotmm(A2,Ai, out = Ai),A1i, out = Ai)
#
#def reflection_mat(fin, fout, fini = None, mode = +1,out = None):
#    A,B = S_mat(fin, fout, fini = fini, mode = mode)
#    if mode == +1:
#        A1p = fin[...,::2,::2]
#        A1m = fin[...,::2,1::2]
#    elif mode == -1:
#        A1p = fin[...,1::2,1::2]
#        A1m = fin[...,1::2,::2]  
#    else:
#        raise ValueError("Unknown propagation mode.")
#    Ai = inv(A, out = out)
#    A1pi = inv(A1p)
#    return dotmm(dotmm(dotmm(A1m,B,out = Ai),Ai, out = Ai),A1pi, out = Ai)

def tr_mat(fmatin, fmatout, fmatini = None, overwrite_fmatin = False, mode = +1, out = None):
    """Computes the 2x2 t and r matrix.
    
    Parameters
    ----------
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    overwrite_fmatin : bool
        Specifies whether fmatin can be overwritten or not.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : (ndarray,ndarray), optional
        Output arrays where results are written.
    """    
    mode = _mode_to_int(mode)
    if overwrite_fmatin == True:
        er = E_mat(fmatin, mode = mode * (-1), copy = True)
    else:
        er = E_mat(fmatin, mode = mode * (-1), copy = False)
    et = E_mat(fmatout, mode = mode, copy = False)
    eti,eri = Etri_mat(fmatin, fmatout, fmatini = fmatini, overwrite_fmatin = overwrite_fmatin, mode = mode, out = out)
    return dotmm(et,eti, out = eti), dotmm(er,eri, out = eri)

def t_mat(fmatin, fmatout, fmatini = None, overwrite_fmatin = False, mode = +1, out = None):
    """Computes the 2x2 t matrix.
    
    Parameters
    ----------
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    overwrite_fmatin : bool
        Specifies whether fmatin can be overwritten or not.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
    """   
    eti = Eti_mat(fmatin, fmatout, fmatini = fmatini, overwrite_fmatin = overwrite_fmatin, mode = mode, out = out)
    et = E_mat(fmatout, mode = mode, copy = False)
    return dotmm(et,eti, out = eti)

def E_mat(fmat, mode = None, copy = True):
    """Computes the E field matrix.
    
    Parameters
    ----------
    fmat : (...,4,4) array
        Field matrix array.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.

    """ 
    mode = _mode_to_int_or_none(mode)
    if mode == +1:
        e = fmat[...,::2,::2]
    elif mode == -1:
        e = fmat[...,::2,1::2]
    else:
        ep = fmat[...,::2,::2]
        en = fmat[...,::2,1::2]
        out = np.zeros_like(fmat)
        out[...,::2,::2] = ep
        out[...,1::2,1::2] = en
        return out 
    return e.copy() if copy else e  

def Eti_mat(fmatin, fmatout, fmatini = None, overwrite_fmatin = False, mode = +1, out = None):
    """Computes the inverse of the E field matrix (no reflections).
    
    Parameters
    ----------
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    overwrite_fmatin : bool
        Specifies whether fmatin can be overwritten or not.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
    """     
    A = E_mat(fmatin, mode = mode, copy = False) 
    #Ai = inv(A, out = out)
    Ai = inv(A)
    St,Sr = S_mat(fmatin, fmatout, fmatini = fmatini, overwrite_fmatin = overwrite_fmatin, mode = mode)
    Sti = inv(St, out = St)
    return dotmm(Sti,Ai, out = out)


def Etri_mat(fmatin, fmatout, fmatini = None, overwrite_fmatin = False, mode = +1, out = None):
    """Computes the inverse of the E field matrix (with reflections).
    
    Parameters
    ----------
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    overwrite_fmatin : bool
        Specifies whether fmatin can be overwritten or not.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
    """       
    out1, out2 = out if out is not None else (None, None)
    A = E_mat(fmatin, mode = mode, copy = False)
    Ai = inv(A, out = out1)  
    St,Sr = S_mat(fmatin, fmatout, fmatini = fmatini, overwrite_fmatin = overwrite_fmatin, mode = mode)
    Sti = inv(St, out = St)
    ei = dotmm(Sti,Ai,out = Ai)
    return ei, dotmm(Sr,ei, out = out2)
    
def E2H_mat(fmat, mode = +1, out = None): 
    """Computes the H field matrix from the field matrix.
    
    Parameters
    ----------
    
    fmat : (...,4,4) array
        Field matrix array.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
    """ 
    mode = _mode_to_int(mode)      
    if mode == +1:
        A = fmat[...,::2,::2]
        B = fmat[...,1::2,::2]
    else:
        A = fmat[...,::2,1::2]
        B = fmat[...,1::2,1::2]
    Ai = inv(A, out = out)
    return dotmm(B,Ai, out = Ai)  

def f_iso(beta = 0., phi = 0., n = 1.):
    """Returns field matrix for isotropic layer of a given refractive index
    and beta, phi parameters
    
    Broadcasting rules apply to all arguments, except `n`
    
    Parameters
    ----------
    
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    n : float
        Refractive index of the medium (1. by default).
    """
    epsv = refind2eps([n]*3)
    epsa = np.zeros(shape = (3,),dtype= FDTYPE)
    alpha, f = field_eigensystem(epsv,epsa, beta, phi)    
    return f

def ffi_iso(beta=0.,phi = 0., n=1):
    """Returns field matrix and inverse of the field matrix for isotropic layer 
    of a given refractive index and beta, phi parameters.
    
    Broadcasting rules apply to all arguments, except `n`
    
    Parameters
    ----------
    
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    n : float
        Refractive index of the medium (1. by default).
    """
    epsv = refind2eps([n]*3)
    epsa = np.zeros(shape = (3,),dtype= FDTYPE)
    alpha, f, fi = field_eigensystemi(epsv,epsa, beta,phi)    
    return f,fi

    


class TransferMatrix1D():
    def __init__(self, kd = 1, epsilon = None, angles = None, beta = None, phi = None):
        self._kd = np.asarray(kd)
        self._epsilon, self._angles = _default_epsv_epsa(epsilon, angles)
        self._beta, self._phi = _default_beta_phi(beta, phi)
        self._field_matrix = None
        self._alpha_matrix = None
        self._ifield_matrix = None
        self._phase_matrix = None
        self._transfer_matrix = None
        self._hzez_matrix = None
        self._rotation_matrix = None
        
    @property   
    def kd(self):
        return self._kd        
        
    @property   
    def epsilon(self):
        return self._epsilon

    @property   
    def angles(self):
        return self._angles 
    
    @property   
    def beta(self):
        return self._beta

    @property   
    def phi(self):
        return self._phi 
    
    def clear_eig(self):
        """Clears out temporary field matrices"""
        self._field_matrix = None
        self._ifield_matrix = None
        self._alpha_matrix = None
        self._phase_matrix = None
        
    def clear_transfer_matrix(self):
        """Clears transfer matrix"""
        self._transfer_matrix = None
        self._hzez_matrix = None
        
    def clear_all(self):
        """Clears all data."""
        self.clear_eig()
        self.clear_transfer_matrix()
       
    def compute_field_eigensystem(self, out = None):
        """Computes eigen field matrices"""
        out = field_eigensystem(self.epsilon,self.angles, self.beta, self.phi, out = out)
        self._alpha_matrix, self._field_matrix  = out
        return out
    
    def compute_field_eigensystemi(self, out = None):
        """Computes eigen field matrices and inverse of the field matrix"""
        out = field_eigensystemi(self.epsilon,self.angles, self.beta, self.phi, out = out)
        self._alpha_matrix, self._field_matrix, self._ifield_matrix = out
        return out
    
    def compute_he_eig(self, out = None):
        """Computes eigen field matrices and hzez matrix"""
        out = he_eig(self.epsilon,self.angles, self.beta, self.phi, out = None)
        self._alpha_matrix, self._field_matrix, self._hzez_matrix = out
        return out
    
    def compute_transfer_matrix(self, with_hzez = False, out = None):
        out = transfer_mat(self.kd, self.epsilon,self.angles, self.beta, self.phi, with_hzez = with_hzez, out = out)
        if with_hzez == True:
            self._transfer_matrix, self._hzez_matrix = out
        else:
            self._transfer_matrix = out
        return out
    
    def get_epsilon_tensor(self):
        """Returns epsilon tensor in the laboratory frame."""
        r = rotation_matrix(self.angles)
        if self.epsilon.shape[-1] == 3:
            return rotate_diagonal_tensor(r,self.epsilon)  
        else:
            return rotate_tensor(r,self.epsilon)  
    
    def get_transfer_matrix(self, copy = False):
        if self._transfer_matrix is None:
            if self._field_matrix is None:
                self._transfer_matrix = transfer_mat(self.kd, self.epsilon,self.angles, self.beta, self.phi)
            else:
                fmat = self.get_field_matrix()
                pmat = self.get_phase_matrix()
                ifmat = self.get_ifield_matrix()
                self._transfer_matrix = dotmdm(fmat,pmat,ifmat)
        out = self._transfer_matrix
        return out if copy == False else out.copy()
        
    def get_field_matrix(self, copy = False):      
        if self._field_matrix is None:
            self.compute_field_eigensystem()
        out = self._field_matrix
        return out if copy == False else out.copy()
    
    def get_ifield_matrix(self, copy = False):      
        if self._ifield_matrix is None:
            if self._field_matrix is None:
                self.compute_field_eigensystemi()
        out = self._ifield_matrix
        return out if copy == False else out.copy()            
    
    def get_phase_matrix(self, copy = False):
        if self._phase_matrix is None:
            if self._alpha_matrix is None:
                alpha = self.get_alpha_matrix()
                self._phase_matrix = phase_mat(alpha,self.kd)
        out = self._phase_matrix
        return out if copy == False else out.copy()
    
    def get_alpha_matrix(self, copy = False):
        if self._alpha_matrix is None:
            self.get_field_matrix() #will also set alpha matrix
        out = self._alpha_matrix
        return out if copy == False else out.copy()
        
    def get_hzez_matrix(self, copy = False):
        if self._hzez_matrix is None:
            self._hzez_matrix = hzez_mat(self.epsilon, self.angles, self.beta, self.phi)
        out = self._hzez_matrix
        return out if copy == False else out.copy()

    def transfer_fvec(self, field, out = None):
        mat = self.get_transfer_matrix()
        return dotmv(mat, field, out = out)
    
    def transfer_hevec(self, field, out = None):
        hzez = self.get_hzez_matrix()
        # the inner part is fvec
        f = field[...,1:-1].copy()
        if out is None:
            f = self.transfer_fvec(f)
            return hevec(f, hzez)
        else:
            #take the inner part and stor into inner part
            self.transfer_fvec(f, out = out[...,1:-1])
            # will only update first and last component of out.
            return hevec(out, hzez)
        
    def print_info(self):
        pass
 
from dtmm2.wave import mask2beta, mask2phi, eigenmask, k0

def _default_beam_mask(mask, k, aspect = 1):
    if mask is None:
        mask = eigenmask((128,128), k, aspect = aspect)
    return mask

def modal_beam_mat(k, epsilon = None,  mask = None, field = "m", aspect = 1.):
    k = np.asarray(k)
    mask = _default_beam_mask(mask, k, aspect)
    eps = np.asarray(epsilon, CDTYPE) if epsilon is not None else np.asarray(1., CDTYPE)
    
    #add axis
    eps = eps[...,None]
    betas = mask2beta(mask,k,aspect)
    phis = mask2phi(mask,k,aspect)
    
    if k.ndim == 0:
        return beam_mat(eps,betas,phis, field = field)
    else:
        out = (beam_mat(eps,betas[i],phis[i],field = field) for i in range(len(k)))
        return tuple(out)

def modal_field_eigensystem(k, epsilon = None, angles = None, normalize = True, mask = None):
    k = np.asarray(k)
    epsilon, angles = _default_epsv_epsa(epsilon, angles)
    mask = _default_beam_mask(mask, k)
    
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

def modal_field_mat(k, epsilon = None, angles = None, normalize = True, mask = None):
    k = np.asarray(k)
    epsilon, angles = _default_epsv_epsa(epsilon, angles)
    mask = _default_beam_mask(mask, k)
    
    #add axis
    epsilon = epsilon[...,None,:]
    angles = angles[...,None,:]
    
    betas = mask2beta(mask,k)
    phis = mask2phi(mask,k)
    
    if k.ndim == 0:
        return field_mat(epsilon,angles, betas, phis, normalize = normalize)
    else:
        out = (field_mat(epsilon,angles, betas[i], phis[i], normalize = normalize) for i in range(len(k0)))
        return tuple(out)
    
def beam_eig(k, epsilon = None, angles = None, normalize = True, mask = None):
    deprecation("Deprecated. Use modal_field_mat instead")
    return modal_field_eigensystem(k, epsilon, angles, normalize, mask)

def modal_transfer_mat(k, d, epsilon = None, angles = None, mask = None, with_hzez = False):
    k = np.asarray(k)
    epsilon, angles = _default_epsv_epsa(epsilon, angles)
    mask = _default_beam_mask(mask, k)
    
    #add axis
    epsilon = epsilon[...,None,:]
    angles = angles[...,None,:]
    
    betas = mask2beta(mask,k)
    phis = mask2phi(mask,k)
    
    if k.ndim == 0:
        return transfer_mat(k*d,epsilon,angles, betas, phis, with_hzez = with_hzez)
    else:
        out = (transfer_mat(k[i]*d,epsilon,angles, betas[i], phis[i], with_hzez = with_hzez) for i in range(len(k0)))
        return tuple(out)

def beam_transfer_mat(k, d, epsilon = None, angles = None, mask = None, with_hzez = False):
    deprecation("Deprecated. Use modal_transfer_mat instead")
    return modal_transfer_mat(k, d, epsilon, angles, mask, with_hzez)

def transfer_beam(mat, beam, hzez = None, out = None):
    if isinstance(mat, tuple):
        if hzez is None:
            hzez = [None] * len(mat)
        if out is None:
            out = [None] * len(mat)
        return tuple((transfer_beam(m,b,h,o) for m, b, h, o in zip(mat,beam,hzez,out)) )
    return transfer_wave(mat, beam, hzez, out)
    
def transfer_wave(mat, wave, hzez = None, out = None):
    wave = np.asarray(wave)
    if wave.shape[-1] == 4:
        return dotmv(mat, wave, out)
    elif wave.shape[-1] == 6:
        fvec = wave[...,1:-1]
        if out is None:
            fvec = transfer_wave(fvec)
            return hevec(fvec, hzez)
        else:
            #take the inner part and stor into inner part
            transfer_wave(fvec, out = out[...,1:-1])
            # will only update first and last component of out.
            return hevec(out, hzez)
    
def transfer_mat(kd, epsilon = None, angles = None, beta = None, phi = None, with_hzez = False, out = None):
    """Computes berreman transfer matrix of a single layer M=F.P.Fi,
    
    Numpy broadcasting rules apply.
    
    Parameters
    ----------
    kd : float
        The kd phase value (layer thickness times wavenumber in vacuum). For 
        forward transform it is a positive number, while for backward trasnform
        set it as a negative number.
    epsilon : (...,3) array or (..., 6) array, optional
        Dielectric tensor eigenvalues array (defaults to unity), or full dielectric
        tensor array (diagonal and off-diagonal values)
    angles : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    cfact : float, optional
        Coherence factor, only used in combination with `4x4_2` method.
    method : str
        One of 4x4 (4x4 berreman - trasnmittance + reflectance), 
        2x2 (2x2 jones - transmittance only), 
        4x4_1 (4x4, single reflections - transmittance only),
        2x2_1 (2x2, single reflections - transmittance only) 
        4x4_2 (4x4, partially coherent reflections - transmittance only) 
    fmatin : ndarray, optional
        Used in combination with 2x2_1 method. It specifies the field matrix of 
        the input media in order to compute fresnel reflections. If not provided 
        it reverts to 2x2 with no reflections.
        
    out : ndarray, optional
    
    Returns
    -------
    cmat : ndarray
        Characteristic matrix of the layer.
    """

    epsilon, angles = _default_epsv_epsa(epsilon, angles)
    beta, phi = _default_beta_phi(beta, phi)
    
    if with_hzez == True:
        if out is None:
            alpha,fmat,hzez = he_eig(epsilon, angles, beta, phi)
        else:
            alpha = np.empty(out.shape[:-1], out.dtype)
            _out1,_out2 = out
            _out = alpha, _out1, _out2 
            alpha,fmat,hzez = he_eig(epsilon, angles, beta, phi, out = _out)
        fmati = inv(fmat)
    else:
        alpha,fmat,fmati = field_eigensystemi(epsilon, angles, beta, phi)

    #TODO: optimize, store to alpha if possible (broadcastable)
    pmat = phase_mat(alpha,kd, out = alpha)
    #pmat = phase_mat(alpha,kd)
    
    if with_hzez == True:
        if out is None:
            return dotmdm(fmat,pmat, fmati, out = fmat), hzez 
        else:
            return dotmdm(fmat,pmat, fmati, out = _out1), hzez
    else:
        #we can overwrite fmat during dotmdm, but not fmati! 
        out = fmat if out is None else out
        return dotmdm(fmat,pmat, fmati, out = out)
        
def hzez_mat(epsilon = None, angles = None, beta = None, phi = None, out = None):
    """Constructs a 2x4 matrix for conversion from field vector (Ex, Hy, Ey, Hx) 
    to Hz,Ez vector"""
    
    epsilon, angles = _default_epsv_epsa(epsilon, angles)
    beta, phi = _default_beta_phi(beta, phi)
    # we mast rotate back to reference frame, so -phi (equivalent to transpose rotation matrix)
    rv = rotation_vector2(phi) 
    return _he_vec(beta,phi,rv,epsilon,angles,_dummy_array24, out = out)
        
    
def layer_mat(kd, epsv = None, epsa = None, beta = 0,phi = 0, cfact = 0.1, method = "4x4", fmatin = None, retfmat = False, out = None):
    """Computes characteristic matrix of a single layer M=F.P.Fi,
    
    Numpy broadcasting rules apply.
    
    Parameters
    ----------
    kd : float
        The kd phase value (layer thickness times wavenumber in vacuum).
    epsv : (...,3) array or (..., 6) array, optional
        Dielectric tensor eigenvalues array (defaults to unity), or full dielectric
        tensor array (diagonal and off-diagonal values)
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    cfact : float, optional
        Coherence factor, only used in combination with `4x4_2` method.
    method : str
        One of 4x4 (4x4 berreman - trasnmittance + reflectance), 
        2x2 (2x2 jones - transmittance only), 
        4x4_1 (4x4, single reflections - transmittance only),
        2x2_1 (2x2, single reflections - transmittance only) 
        4x4_2 (4x4, partially coherent reflections - transmittance only) 
    fmatin : ndarray, optional
        Used in combination with 2x2_1 method. It specifies the field matrix of 
        the input media in order to compute fresnel reflections. If not provided 
        it reverts to 2x2 with no reflections.
        
    out : ndarray, optional
    
    Returns
    -------
    cmat : ndarray
        Characteristic matrix of the layer.
    """    
    if method in ("2x2","2x2_1"):
        alpha,fmat = field_eigensystem(epsv,epsa, beta, phi)
        f = E_mat(fmat, mode = +1, copy = False)
        if fmatin is not None and method == "2x2_1":
            fi = Eti_mat(fmatin, fmat, mode = +1)
        else:
            fi = inv(f)
        pmat = phase_mat(alpha[...,::2],kd)

    elif method in ("4x4","4x4_1","4x4_2"):
        alpha,fmat,fi = field_eigensystemi(epsv,epsa, beta, phi)
        fmat = normalize_f(fmat)
        fi = inv(fmat)
        f = fmat
            
        if method == "4x4_2":
            np.add(alpha[...,1::2],alpha[...,1::2].real*2*1j*cfact, out = alpha[...,1::2])

        pmat = phase_mat(alpha,-kd)
        if method == "4x4_1":
            pmat[...,1::2] = 0.
    else:
        raise ValueError("Unknown method!")
        
    out = dotmdm(f,pmat,fi,out = out) 
    
    if retfmat == False:
        return out   
    else:
        return fmat, out 

def stack_mat(kd,epsv,epsa, beta = 0, phi = 0, cfact = 0.01, method = "4x4", out = None):
    """Computes a stack characteristic matrix M = M_1.M_2....M_n if method is
    4x4, 4x2(2x4) and a characteristic matrix M = M_n...M_2.M_1 if method is
    2x2.
    
    Note that this function calls :func:`layer_mat`, so numpy broadcasting 
    rules apply to kd[i], epsv[i], epsa[i], beta and phi. 
    
    Parameters
    ----------
    kd : array of floats
        A sequence of phase values (layer thickness times wavenumber in vacuum).
        len(kd) must match len(epsv) and len(epsa).
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    cfact : float
        Coherence factor, only used in combination with `4x4_r` and `4x4_2` methods.
    method : str
        One of 
        4x4 (4x4 berreman), 
        2x2 (2x2 jones), 
        4x4_1 (4x4, single reflections - transmittance only), 
        2x2_1 (2x2, single reflections), 
        4x4_2 (4x4, incoherent reflections - transmittance only) 
    out : ndarray, optional
    
    Returns
    -------
    cmat : ndarray
        Characteristic matrix of the stack.
    """
    t0 = time.time()
    mat = None
    tmat = None
    fmat = None
    n = len(kd)

    verbose_level = DTMMConfig.verbose
    if verbose_level > 1:
        print ("Building stack matrix.")
    for pi,i in enumerate(range(n)):
        print_progress(pi,n) 
        if method == "2x2_1":
            fmat, mat = layer_mat(kd[i],epsv[i],epsa[i],beta = beta, phi = phi, cfact = cfact, method = method, fmatin = fmat, out = mat, retfmat = True)
        else:
            mat = layer_mat(kd[i],epsv[i],epsa[i],beta = beta, phi = phi, cfact = cfact, method = method, out = mat)

        if pi == 0:
            if out is None:
                out = mat.copy()
            else:
                out[...] = mat
        else:
            if tmat is not None:
                dotmm(tmat,mat,mat)
            if method.startswith("2x2"):
                dotmm(mat,out,out)
            else:
                dotmm(out,mat,out)
    print_progress(n,n) 
    t = time.time()-t0
    if verbose_level >1:
        print("     Done in {:.2f} seconds!".format(t))  
    return out 


    
def system_mat(cmat = None,fmatin = None, fmatout = None, fmatini = None, fmatouti = None, transfer = "backward", out = None):
    """Computes a system matrix from a characteristic matrix. 
    For backward transfer it does Fin-1.C.Fout
    For forward transfer it does Fout-1.C.Fin
    
    Parameters
    ----------
    cmat : (...,4,4) array
        Characteristic matrix.
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    out : ndarray, optional
        Output array where results are written.
    """
    if transfer == "forward":
        #matrices roles are reversed
        fmatin, fmatini, fmatout, fmatouti = fmatout, fmatouti, fmatin ,fmatini
    elif transfer != "backward":
        raise ValueError("Unknown transfer direction.")
    
    if fmatini is None:
        if fmatin is None:
            fmatin = f_iso()
        fmatini = inv(fmatin)
    if fmatout is None:
        if fmatouti is not None:
            fmatout = inv(fmatouti)
        else:
            fmatout = fmatin
    if cmat is not None:
        if cmat.shape[-1] == 8:
            dotmm(fmatini,cmat[...,0:4,0:4],out = cmat[...,0:4,0:4])
            dotmm(cmat[...,0:4,0:4],fmatout,out = cmat[...,0:4,0:4])
            dotmm(fmatini,cmat[...,4:8,4:8],out = cmat[...,4:8,4:8])
            dotmm(cmat[...,4:8,4:8],fmatout,out = cmat[...,4:8,4:8])
            if out is None:
                out = np.empty_like(cmat[...,0:4,0:4])
            
            out[...] = dotmm(_m0,dotmm(cmat,_m1))
            return out

        else:
            out = dotmm(fmatini,cmat,out = out)
            return dotmm(out,fmatout,out = out)  
    else:
        return dotmm(fmatini,fmatout,out = out)


def reflection_mat(smat, transfer = 'backward',out = None):
    """Computes a 4x4 reflection matrix.
    
    Parameters
    ----------
    smat : (...,4,4) array
        System matrix.
    transfer: str
        Either 'backward' or 'forward', specifying the direction in which
        the system matrix transfers the field vector.
    out : ndarray, optional
        Output array where results are written.
    """
    m1 = np.zeros_like(smat)
    m2 = np.zeros_like(smat)
    #fill diagonals
    if transfer == 'backward':
        for i in range(smat.shape[-1]//2):
            m1[...,i*2+1,i*2+1] = 1.
            m2[...,i*2,i*2] = -1.
        m1[...,:,0::2] = -smat[...,:,0::2]
        m2[...,:,1::2] = smat[...,:,1::2]

    elif transfer ==  'forward':
        for i in range(smat.shape[-1]//2):
            m1[...,i*2,i*2] = 1.
            m2[...,i*2+1,i*2+1] = -1.   
        m1[...,:,1::2] = -smat[...,:,1::2]
        m2[...,:,0::2] = smat[...,:,0::2]

    else:
        raise ValueError('Uknown transfer direction')
        
    m1 = inv(m1)
    out = dotmm(m1,m2, out = out)
    return out

def Si_mat(smat):
    m = np.zeros_like(smat)
    #fill diagonals
    for i in range(smat.shape[-1]//2):
        m[...,i*2+1,i*2+1] = 1.
    m[...,:,1::2] = -smat[...,:,0::2]
    m = inv(m)
    return m    

def fvec2E(fvec, fmat = None, fmati = None, mode = +1, inplace = False):
    """Converts field vector to E vector. If inplace == True, it also 
    makes fvec forward or backward propagating. 
    
    Parameters
    ----------
    fvec : (...,4,4) array
        Field vector array.
    fmat : (...,4,4) array
        Field matrix array.
    fmati : (...,4,4) array, optional
        The inverse of the field matrix. If not provided it is computed from `fmat`.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    inplace : bool, optional
    """
    mode = _mode_to_int(mode)
    if inplace == True:
        out  = fvec
    else:
        out = None
    if fmat is None:
        fmat = f_iso()
    pmat = projection_mat(fmat, fmati = fmati, mode = mode)
    return dotmv(pmat,fvec, out = out)[...,::2]
    
def E2fvec(evec, fmat = None, mode = +1, out = None):
    """Converts E vector to field vector
    
    Parameters
    ----------
    evec : (...,2) array
        E field vector array.
    fmat : (...,4,4) array
        Field matrix array.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
    """
    evec = np.asarray(evec)
    if fmat is None:
        fmat = f_iso()
    e2h = E2H_mat(fmat, mode = mode)
    hvec = dotmv(e2h, evec)
    if out is None:
        out = np.empty(shape = evec.shape[:-1] + (4,), dtype = hvec.dtype) #hvec is complex
    out[...,::2] = evec
    out[...,1::2] = hvec
    return out
    
# def transmit2x2(fvecin, cmat, fmatout = None, tmatin = None, tmatout = None, fvecout = None):
#     """Transmits field vector using 2x2 method.
    
#     This functions takes a field vector that describes the input field and
#     computes the output transmited field using the 2x2 characteristic matrix.
    
#     Parameters
#     ----------
#     fvecin : (...,4) array
#         Input field vector array. This function will update the input array  
#         with the calculated reflected field.
#         Characteristic matrix.
#     fmatout : (...,4,4) array
#         Output field matrix array.
#     tmatin : (...,2,2) array
#         The transmittance matrix from the input medium to the first layer.
#     tmatout : (...,2,2) array, optional
#         The transmittance matrix from the last layer to the output maedium.
#     fvecout : (...,4) array, optional
#         The ouptut field vector array. This function will update the output array 
#         with the calculated transmitted field.
    
#     """
#     b = np.broadcast(fvecin[...,0][...,None,None],cmat)
#     if fmatout is None:
#         fmatout = f_iso(1,0,0) 
#     if fvecout is not None:
#         fvecout[...] = 0 
#     else:   
#         fvecout = np.zeros(b.shape[:-2] + (4,), fvecin.dtype)
        
#     if tmatin is not None:
#         evec = dotmv(tmatin, fvecin[...,::2], out = fvecout[...,::2])
#     else:
#         evec = fvecin[...,::2]
#     eout = dotmv(cmat, evec, out = fvecout[...,::2])
#     if tmatout is not None:
#         eout = dotmv(tmatout, eout, out = fvecout[...,::2])
#     e2h = E2H_mat(fmatout, mode = +1)
#     hout = dotmv(e2h, eout, out = fvecout[...,1::2])
#     return fvecout

def avec2svec(avecin, avecout = None, out = None):
    """Converts an amplitude vector(s) to a scattering vector.
    
    Parameters
    ----------
    avecin : ndarray
        The amplitude vector on the input size
    avecout : ndarray, optional
        The amplitude vector on the output size. Defaults to zeros.
    out : ndarray, optional
        The output array.
    """
    if out is None:
        out = np.empty_like(avecin)
    out[...,0::2] = avecin[...,0::2]
    if avecout is not None:
        out[...,1::2] = avecout[...,1::2]
    else:
        out[...,1::2] = 0.
    return out

def svec2avec(svec, avecin = None, avecout = None):
    """Converts a scattering vector to input,output amplitude vectors
    
    Parameters
    ----------
    svec : ndarray
        A scattering vector
    avecin : ndarray, optional
        Amplitude vector on the input size. The refelcted part of the smat will
        be set to this vector (the transmitted part will remain intact).
    avecout : ndarray, optional
        Amplitude vector on the output size. The transmitted part of the smat will
        be set to this vector (the reflected part will remain intact).
    
    Returns
    -------
    out : ndarray, ndarray
        A tuple of input and ouptut amplitude vectors.
    
    """
    if avecin is None:
        avecin = np.zeros_like(svec)
    if avecout is None:
        avecout = np.zeros_like(svec)
    avecin[...,1::2] = svec[...,1::2]
    avecout[...,0::2] = svec[...,0::2]
    return avecin, avecout

def reflect_svec(svec, rmat, out = None):
    b = np.broadcast(svec[..., None],rmat[...,0:4,0:4])
    
    if svec.shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
    
    svec = np.broadcast_to(svec, b.shape[:-1])
    return dotmv(rmat, svec, out = out)

def reflect_avec(avecin, rmat, avecout = None, gvecin = None, gvecout = None, out_type = "full"):
    """Reflects/Transmits amplitude vector using 4x4 reflection matrix.
    
    This functions takes a field vector that describes the input field and
    computes the output transmited field and also updates the input field 
    with the reflected waves.
   
    Parameters
    ----------
    avecin : (...,4) array
        Input amplitude vector array. This function will update the input array  
        with the calculated reflected field
    rmat : (...,4,4) array
        Reflection matrix.
    avecout : (...,4) array, optional
        The ouptut amplitude vector array. This function will update the output array 
        with the calculated transmitted field.
    gvecin : (...,4) array, optional
        Specifies the amplitude gain vector at the input side. 
    gvecout : (...,4) array, optional
        Specifies the amplitude gain vector at the output side. 
    
    """
    svec = avec2svec(avecin, avecout)
    svec = reflect_svec(svec, rmat)
    
    if out_type == "full":
        avecin, avecout = svec2avec(svec, avecin, avecout)
    else:
        avecin, avecout = svec2avec(svec)

    
    b = np.broadcast(avecin[..., None],rmat[...,0:4,0:4])
    
    if avecin.shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
     
    avecin = np.broadcast_to(avecin, )

        
    avec = avecin
    bvec = avecout
    
    a = np.zeros(b.shape[:-1], avec.dtype)
    a[...,0::2] = avec[...,0::2]
    avec = a.copy()#so that it broadcasts

    if gvecin is not None:
        a[...,0::2] -= gvecin[...,0::2]
        
    if avecout is not None:
        a[...,1::2] = bvec[...,1::2] 
    else:
        bvec = np.zeros_like(avec)
        
    if gvecout is not None:
        a[...,1::2] -= gvecout[...,1::2]
        

    out = dotmv(rmat,a, out = a)
    
    if gvecin is not None:
        out[...,1::2] += gvecin[...,1::2]

    if gvecout is not None:
        out[...,0::2] += gvecout[...,0::2]
        
    return out
        
    avecin[...,1::2] = out[...,1::2]
    bvec[...,::2] = out[...,::2]
        
    return bvec

def reflect_avec(avecin, rmat, avecout = None, gvecin = None, gvecout = None):
    """Reflects/Transmits amplitude vector using 4x4 reflection matrix.
    
    This functions takes a field vector that describes the input field and
    computes the output transmited field and also updates the input field 
    with the reflected waves.
   
    Parameters
    ----------
    avecin : (...,4) array
        Input amplitude vector array. This function will update the input array  
        with the calculated reflected field
    rmat : (...,4,4) array
        Reflection matrix.
    avecout : (...,4) array, optional
        The ouptut amplitude vector array. This function will update the output array 
        with the calculated transmitted field.
    gvecin : (...,4) array, optional
        Specifies the amplitude gain vector at the input side. 
    gvecout : (...,4) array, optional
        Specifies the amplitude gain vector at the output side. 
    """
    b = np.broadcast(avecin[..., None],rmat[...,0:4,0:4])
    
    if avecin.shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
      
    
    out = transmit_avec(avecin,rmat,avecout,gvecin,gvecout)
    
    avecin[...,1::2] = out[...,1::2]
    if avecout is None:
        avecout = np.zeros_like(out)
    avecout[...,::2] = out[...,::2]
        
    return avecout
    

def reflect_fvec(fvecin, rmat, fmatin = None, fmatout = None, fmatini = None, fmatouti = None, fvecout = None, gvecin = None, gvecout = None):
    """Reflects/Transmits field vector using 4x4 reflection matrix.
    
    This functions takes a field vector that describes the input field and
    computes the output transmited field and also updates the input field 
    with the reflected waves.
   
    Parameters
    ----------
    fvecin : (...,4) array
        Input field vector array. This function will update the input array  
        with the calculated reflected field
    rmat : (...,4,4) array
        Reflection matrix.
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    fmatouti : (...,4,4) array, optional
        Inverse of the output field matrix array. If not provided, it is computed
        from `fmatout`.
    fvecout : (...,4) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.
    gvecin : (...,4) array, optional
        Specifies the field gain vector at the input side. 
    gvecout : (...,4) array, optional
        Specifies the field gain vector at the output side. 
    """
    b = np.broadcast(fvecin[..., None],rmat[...,0:4,0:4], fmatin, fmatout)
    
    if fvecin.shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
    if fvecout is not None and fvecout.shape != b.shape[:-1]:
        raise ValueError("Output field vector should have shape of {}".format(b.shape[:-1]))
    if fmatini is None:
        if fmatin is None:
            fmatin = f_iso()
        fmatini = inv(fmatin)
    if fmatin is None:
        fmatin = inv(fmatini)
    if fmatouti is None:
        if fmatout is None:
            fmatout = fmatin
            fmatouti = fmatini
        else:
            fmatouti = inv(fmatout)
    if fmatout is None:
        fmatout = inv(fmatouti)
        
    avecin = dotmv(fmatini,fvecin)
    
    if gvecin is not None:
        gvecin = dotmv(fmatini,gvecin)

    if gvecout is not None:
        gvecout = dotmv(fmatouti,gvecout)
        
    if fvecout is not None:
        avecout = dotmv(fmatouti,fvecout, out = fvecout)
    else:
        avecout = None
        
    avecout = reflect_avec(avecin,rmat,avecout,gvecin,gvecout)
        
    dotmv(fmatin,avecin, out = fvecin)    
    return dotmv(fmatout,avecout, out = fvecout)

def reflect(fvecin, rmat, fmatin = None, fmatout = None, fmatini = None, fmatouti = None, fvecout = None, gvecin = None, gvecout = None):
    """Reflects/Transmits field vector using 4x4 reflection matrix.
    
    This functions takes a field vector that describes the input field and
    computes the output transmited field and also updates the input field 
    with the reflected waves.
   
    Parameters
    ----------
    fvecin : (...,4) array
        Input field vector array. This function will update the input array  
        with the calculated reflected field
    rmat : (...,4,4) array
        Reflection matrix.
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    fmatouti : (...,4,4) array, optional
        Inverse of the output field matrix array. If not provided, it is computed
        from `fmatout`.
    fvecout : (...,4) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.
    gvecin : (...,4) array, optional
        Specifies the field gain vector at the input side. 
    gvecout : (...,4) array, optional
        Specifies the field gain vector at the output side. 
    """
    b = np.broadcast(asvec(fvecin)[..., None],rmat[...,0:4,0:4], asmmat(fmatin), asmmat(fmatout))
    
    if asvec(fvecin).shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
    if fvecout is not None and asvec(fvecout).shape != b.shape[:-1]:
        raise ValueError("Output field vector should have shape of {}".format(b.shape[:-1]))
    if fmatini is None:
        if fmatin is None:
            fmatin = f_iso()
        fmatini = inv(asmmat(fmatin))
    if fmatin is None:
        fmatin = inv(asmmat(fmatini))
    if fmatouti is None:
        if fmatout is None:
            fmatout = fmatin
            fmatouti = fmatini
        else:
            fmatouti = inv(asmmat(fmatout))
    if fmatout is None:
        raise ValueError("aa")
        
    avec = dotmv(fmatini,asvec(fvecin))
    
    
    a = np.zeros(b.shape[:-1], avec.dtype)
    a[...,0::2] = avec[...,0::2]
    avec = a.copy()#so that it broadcasts

    if gvecin is not None:
        gvecin = dotmv(fmatini,asvec(gvecin))

    if gvecout is not None:
        gvecout = dotmv(fmatouti,asvec(gvecout))

    if gvecin is not None:
        a[...,0::2] -= gvecin[...,0::2]
        

    if fvecout is not None:
        bvec = dotmv(fmatouti,asvec(fvecout))
        a[...,1::2] = bvec[...,1::2] 
    else:
        bvec = np.zeros_like(avec)
        
    if gvecout is not None:
        a[...,1::2] -= gvecout[...,1::2]
        
    _out = dotmv(rmat,a)
    
    avec[...,1::2] = _out[...,1::2]
    bvec[...,::2] = _out[...,::2]
    
    if gvecin is not None:
        avec[...,1::2] += gvecin[...,1::2]

    if gvecout is not None:
        bvec[...,0::2] += gvecout[...,0::2]
        
    dotmv(fmatin,avec,out = fvecin)   
    return dotmv(fmatout,bvec,out = fvecout)


def transmit2x2(fvecin, cmat, fmatin = None, fmatout = None, fmatini = None, fmatouti = None, tmatin = None, tmatout = None, fvecout = None):
    if fmatini is None:
        if fmatin is None:
            fmatin = f_iso()
        fmatini = inv(fmatin)
    if fmatin is None:
        fmatin = inv(fmatini)
    if fmatouti is None:
        if fmatout is None:
            fmatout = fmatin
            fmatouti = fmatini
        else:
            fmatouti = inv(fmatout)
    if fmatout is None:
        fmatout = inv(fmatouti)

    Ein = fvec2E(fvecin, fmati = fmatini)
    if tmatin is not None:
        Ein = dotmv(tmatin, Ein, out = Ein)

    Eout = dotmv(cmat,Ein, out = Ein)
    if tmatout is not None:
        Eout = dotmv(tmatout, Eout, out = Eout)    
    
    fvecout = E2fvec(Eout, fmat = fmatout, out = fvecout)
    return fvecout

def transmit4x4(fvecin, cmat = None, fmatin = None, fmatout = None, fmatini = None, fmatouti = None, fvecout = None):
    """Reflects/Transmits field vector using 4x4 method.
    
    This functions takes a field vector that describes the input field and
    computes the output transmited field and also updates the input field 
    with the reflected waves.
   
    Parameters
    ----------
    fvecin : (...,4) array
        Input field vector array. This function will update the input array  
        with the calculated reflected field
    cmat : (...,4,4) array
        Characteristic matrix.
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    fmatouti : (...,4,4) array, optional
        Inverse of the output field matrix array. If not provided, it is computed
        from `fmatout`.
    fvecout : (...,4) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.
    """
    b = np.broadcast(fvecin[..., None],cmat[...,0:4,0:4], fmatin, fmatout)
    
    if fvecin.shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
    if fvecout is not None and fvecout.shape != b.shape[:-1]:
        raise ValueError("Output field vector should have shape of {}".format(b.shape[:-1]))
    if fmatini is None:
        if fmatin is None:
            fmatin = f_iso()
        fmatini = inv(fmatin)
    if fmatin is None:
        fmatin = inv(fmatini)
    if fmatouti is None:
        if fmatout is None:
            fmatout = fmatin
            fmatouti = fmatini
        else:
            fmatouti = inv(fmatout)
    if fmatout is None:
        fmatout = inv(fmatouti)
        
    smat = system_mat(cmat = cmat,fmatini = fmatini, fmatout = fmatout)
     
    avec = dotmv(fmatini,fvecin)
    
    
    a = np.zeros(b.shape[:-1], avec.dtype)
    a[...,0::2] = avec[...,0::2]
    avec = a.copy()#so that it broadcasts

    if fvecout is not None:
        bvec = dotmv(fmatouti,fvecout)
        a[...,1::2] = bvec[...,1::2] 
    else:
        bvec = np.zeros_like(avec)

    r = reflection_mat(smat)
    out = dotmv(r,a, out = fvecout)
    
    avec[...,1::2] = out[...,1::2]
    bvec[...,::2] = out[...,::2]
        
    dotmv(fmatin,avec,out = fvecin)    
    return dotmv(fmatout,bvec,out = out)


def transmit(fvecin, cmat = None, fmatin = None, fmatout = None, fmatini = None, fmatouti = None, tmatin = None, tmatout = None, fvecout = None):
    """Reflects/Transmits field vector using 4x4 method.
    
    This functions takes a field vector that describes the input field and
    computes the output transmited field and also updates the input field 
    with the reflected waves.
   
    Parameters
    ----------
    fvecin : (...,4) array
        Input field vector array. This function will update the input array  
        with the calculated reflected field
    cmat : (...,4,4) array
        Characteristic matrix.
    fmatin : (...,4,4) array
        Input field matrix array.
    fmatout : (...,4,4) array
        Output field matrix array.
    fmatini : (...,4,4) array
        Inverse of the input field matrix array.
    fmatouti : (...,4,4) array, optional
        Inverse of the output field matrix array. If not provided, it is computed
        from `fmatout`.
    tmatin : (...,2,2) array
        Input transmission matrix for 2x2 method only.
    tmatout : (...,2,2) array
        Output transmission matrix for 2x2 method only.        
    fvecout : (...,4) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.
    """
    if cmat is None:
        raise ValueError("`cmat` is a required argument.")

    if cmat.shape[-1] == 2:
        # a 2x2 problem
        return transmit2x2(fvecin,cmat, fmatin = fmatin, fmatout = fmatout, fmatini = fmatini, fmatouti = fmatouti, tmatin = tmatin, tmatout = tmatout, fvecout = fvecout )
    else:
        # must be 4x4 
        return transmit4x4(fvecin,cmat, fmatin = fmatin, fmatout = fmatout, fmatini = fmatini, fmatouti = fmatouti, fvecout = fvecout )
    


def transfer4x4(fvecin, kd, epsv, epsa,  beta = 0., phi = 0., nin = 1., nout = 1., 
             method = "4x4", reflect_in = False, reflect_out = False, fvecout = None):
    """Tranfers field using 4x4 method.
    
    see also :func:`transfer`
    
    Parameters
    ----------
    fvecin : (...,4) array
        Input field vector array. This function will update the input array  
        with the calculated reflected field
    kd : array of floats
        A sequence of phase values (layer thickness times wavenumber in vacuum).
        len(kd) must match len(epsv) and len(epsa).
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    nin : float
        Input layer refractive index.
    nout : float
        Output layer refractive index.
    method : str
        Any of 4x4, 4x4_1, 4x4_2.
    fvecout : (...,4) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.
    """
    if reflect_in == True or reflect_out == True:
        raise ValueError("options reflect_in and reflect_out are not yet supported")
    
    if method not in ("4x4", "4x4_1","4x4_2"):
        raise ValueError("Unknown method '{}'!".format(method))
           
    fveci = fvecin
    fvecf = fvecout
    
    fmatin = f_iso(n = nin, beta  = beta, phi = phi)
    fmatout = f_iso(n = nout, beta  = beta, phi = phi)
        
    if reflect_in == True:
        
        #make fresnel reflection of the input (forward propagating) field
        fin = f_iso(n = nin, beta  = beta, phi = phi)
        alpha,fmatin = field_eigensystem(beta = beta, phi = phi, epsilon = epsv[0], angles = epsa[0])
        
        t = T_mat(fmatin = fin, fmatout = fmatin, mode = +1)
        fveci = dotmv(t,fveci, out = fveci)
        
#        tmati = t_mat(fin,fmatin, mode = +1)
#        evec0 = fvec2E(fveci, fin, mode = +1)
#        evec = dotmv(tmati,evec0)
#        fveci = E2fvec(evec,fmatin, mode = +1)
#        fvecin = E2fvec(evec0,fin, mode = +1, out = fvecin)
    else:
        fmatin = f_iso(n = nin, beta  = beta, phi = phi)
      
    if reflect_out == True:
        #make fresnel reflection of the output (backward propagating) field
        alpha,fmatout = field_eigensystem(beta = beta, phi = phi, epsilon = epsv[-1], angles = epsa[-1])
        fout = f_iso(n = nout, beta  = beta, phi = phi)
        if fvecf is not None:
            t = T_mat(fmatin = fout, fmatout = fmatout, mode = -1)
            fvecf = dotmv(t,fvecf)            
            
#            tmatf = t_mat(fmatout,fout, mode = -1)
#            evec0 = fvec2E(fvecf, fout, mode = -1)
#            evec = dotmv(tmatf,evec) 
#            fvecf = E2fvec(evec,fmatout, mode = -1)
#            fvecout = E2fvec(evec0,fout, mode = -1, out = fvecout)
    else:
        fmatout = f_iso(n = nout, beta  = beta, phi = phi)
    
    cmat = stack_mat(kd, epsv, epsa, method = method)
    smat = system_mat(cmat, fmatin, fmatout)
    rmat = reflection_mat(smat)
    fvecf = reflect(fveci, rmat = rmat, fmatin = fmatin, fmatout = fmatout, fvecout = fvecf)

    if reflect_in == True:
        #make fresnel reflection of the input (backward propagating) field
        t = T_mat(fmatin = fmatin, fmatout = fin, mode = -1)
        fveci = dotmv(t,fveci, out = fvecin)        
        
#        tmati = t_mat(fin,fmatin, mode = -1)
#        evec = fvec2E(fveci, mode = -1)
#        evec = dotmv(tmati,evec)
#        fveci = E2fvec(evec,fout, mode = -1) 
#        np.add(fvecin, fveci, out = fvecin)


    if reflect_out == True:
        #make fresnel reflection of the output (forward propagating) field
        
        t = T_mat(fmatin = fmatout, fmatout = fout, mode = 1)
        fvecf = dotmv(t,fvecf, out = fvecout)    
#        tmati = t_mat(fmatout,fout, mode = +1)
#        evec = fvec2E(fvecf, mode = +1)
#        evec = dotmv(tmati,evec)
#        fvecf = E2fvec(evec,fout, mode = +1) 
#        fvecf = np.add(fvecout, fvecf, out = fvecout)  

    return fvecf

def transfer2x2(evec, kd, epsv, epsa,  beta = 0., phi = 0., nin  = None, nout = None, 
             method = "2x2", out = None):
    """Tranfers E-vec using 2x2 scattering matrices.
    
    Parameters
    ----------
    evec : (...,2) array
        Input E-field vector array. This function will update the input array  
        with the calculated reflected field
    kd : array of floats
        A sequence of phase values (layer thickness times wavenumber in vacuum).
        len(kd) must match len(epsv) and len(epsa).
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    nin : float
        Input layer refractive index.
    nout : float
        Output layer refractive index.
    method : str
        Any of 2x2, 2x2_1.
    out : (...,2) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.
"""
    
    if method not in ("2x2", "2x2_1"):
        raise ValueError("Unknown method!")
        
    if nin is not None:
       fin = f_iso(n = nin, beta  = beta, phi = phi)
       alpha,fout = field_eigensystem(beta = beta, phi = phi, epsilon = epsv[0], angles = epsa[0])
       tmat = t_mat(fin,fout)
       evec = dotmv(tmat,evec)
    
    cmat = stack_mat(kd, epsv, epsa, method = method)
    evec = dotmv(cmat,evec, out = out)
    
    if nout is not None:
       fout = f_iso(n = nout, beta  = beta, phi = phi)
       alpha,fin = field_eigensystem(beta = beta, phi = phi, epsilon = epsv[-1], angles = epsa[-1])
       tmat = t_mat(fin,fout)
       dotmv(tmat,evec, out = evec)  
       
    return evec

def transfer(fvecin, kd, epsv, epsa,  beta = 0., phi = 0., nin = 1., nout = 1., 
             method = "2x2", reflect_in = False, reflect_out = False, fvecout = None):
    """Transfer input field vector through a layered material specified by the propagation
    constand k*d, eps tensor (epsv, epsa) and input and output isotropic media.
    
    Parameters
    ----------
    fvecin : (...,4) array
        Input field vector array. This function will update the input array  
        with the calculated reflected field
    kd : array of floats
        A sequence of phase values (layer thickness times wavenumber in vacuum).
        len(kd) must match len(epsv) and len(epsa).
    epsv : (...,3) array, optional
        Dielectric tensor eigenvalues array (defaults to unity).
    epsa : (...,3) array, optional
        Euler rotation angles (psi, theta, phi) (defaults to (0.,0.,0.)).
    beta : float, optional
        The beta parameter of the field (defaults to 0.)
    phi : float, optional
        The phi parameter of the field (defaults to 0.)
    nin : float
        Input layer refractive index.
    nout : float
        Output layer refractive index.
    method : str
        Any of 4x4, 2x2, 2x2_1 or 4x4_1, 4x4_2, 4x4_r
    reflect_in : bool
        Defines how to treat reflections from the input media and the first layer.
        If specified it does an incoherent reflection from the first interface.
    reflect_out : bool
        Defines how to treat reflections from the last layer and the output media.
        If specified it does an incoherent reflection from the last interface.
    fvecout : (...,4) array, optional
        The ouptut field vector array. This function will update the output array 
        with the calculated transmitted field.                
    """
    
    if method.startswith("2x2"):
        fin = f_iso(n = nin, beta  = beta, phi = phi)
        fout = f_iso(n = nout, beta  = beta, phi = phi)
        evec =  fvec2E(fvecin, fmat = fin, mode = +1)
        nin = nin if reflect_in == True else None
        nout = nout if reflect_out == True else None
        evec = transfer2x2(evec, kd, epsv, epsa,  beta = beta, phi = phi, nin  = nin, nout = nout, 
             method = method)
        return E2fvec(evec,fout, mode = +1, out = fvecout) 
    else:
        return transfer4x4(fvecin, kd, epsv, epsa,  beta = beta, phi = phi, nin = nin, nout = nout, 
             method = method,  reflect_in = reflect_in, reflect_out = reflect_out, fvecout = fvecout)        
       
transfer1d = transfer
        
def amplitude_vector(jones = (1,0), amplitude = 1., mode = +1, out = None):
    """Constructs amplitude vector.
    
    Numpy broadcasting rules apply for jones, and amplitude parameters
    
    Parameters
    ----------
    jones : jonesvec
        A jones vector, describing the polarization state of the field.
    amplitude : complex
        Amplitude of the field.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
        
    Returns
    -------
    avec : ndarray
        Amplitude vector of shape (4,).
        
    Examples
    --------
    
    X polarized light with amplitude = 1
    >>> avec()
    array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j])
    
    X polarized light with amplitude 1 and y polarized light with amplitude 2.
    >>> b = avec(jones = ((1,0),(0,1)),amplitude = (1,2))
    >>> b[0]
    array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j])
    >>> b[1]
    array([0.+0.j, 0.+0.j, 2.+0.j, 0.+0.j])
    """
    mode = _mode_to_int(mode)
    jones = np.asarray(jones)
    amplitude = np.asarray(amplitude)  
    c,s = jones[...,0], jones[...,1] 
    b = np.broadcast(c, amplitude)
    shape = b.shape + (4,)
    if out is None:
        out = np.empty(shape,CDTYPE)
    assert out.shape[-1] == 4
    if mode == +1:
        out[...,0] = c
        out[...,2] = s
        out[...,1] = 0.
        out[...,3] = 0.
    else:
        out[...,1] = c
        out[...,3] = s 
        out[...,0] = 0.
        out[...,2] = 0.

    out = np.multiply(out, amplitude[...,None] ,out = out)     
    return out

def field_vector(fmat, jones = (1,0),  amplitude = 1., mode = +1, out = None):
    """Build field vector form a given polarization state, amplitude and mode.
    
    This function calls avec and then avec2fvec, see avec for details.
    
    Parameters
    ----------
    fmat : (...,4,4) array
        Field matrix array.
    jones : jonesvec
        A jones vector, describing the polarization state of the field.
    amplitude : complex
        Amplitude of the field.
    mode : int
        Either +1, for forward propagating mode, or -1 for negative propagating mode.
    out : ndarray, optional
        Output array where results are written.
    
    Returns
    -------
    fvec : ndarray
        Field vector of shape (...,4).
    
    Examples
    --------
    
    X polarized light traveling at beta = 0.4 and phi = 0.2 in medium with n = 1.5
    
    >>> fmat = f_iso(beta = 0.4, phi = 0.2, n = 1.5)
    >>> m = fvec(fmat, jones = jonesvec((1,0), phi = 0.2))
    
    This is equivalent to
    
    >>> a = avec(jones = jonesvec((1,0), phi = 0.2))
    >>> ma = avec2fvec(a,fmat)
    >>> np.allclose(ma,m)
    True
    """
    #a.shape != out.shape in general, so we are not using out argument here
    a = amplitude_vector(jones, amplitude, mode)
    return field2amplitude(a, fmat, out = out)

def field2amplitude(fmat, fvec, normalize_fmat = True, out = None):
    """Converts field vector to amplitude vector
    
    Parameters
    ----------
    fvec : ndarray
        Input field vector
    fmat : ndarray
        Field matrix 
    normalize_fmat : bool, optional
        Setting this to false will not normalize the field matrix. In this case 
        user has to make sure that the normalization of the field matrix has 
        been performed prior to calling this function by calling normalize_f.
    out : ndarray, optional
        Output array
        
    Returns
    -------
    avec : ndarray
        Amplitude vector
    """
    if normalize_fmat == True:
        fmat = normalize_field_matrix(fmat)
    fmati = inv(asmmat(fmat))
    return dotmv(fmati,asvec(fvec), out = out)


def amplitude2field(fmat, avec, normalize_fmat = True, out = None):
    """Converts amplitude vector to field vector
    
    Parameters
    ----------
    avec : ndarray
        Input amplitude vector
    fmat : ndarray
        Field matrix 
    normalize_fmat : bool, optional
        Setting this to false will not normalize the field matrix. In this case 
        user has to make sure that the normalization of the field matrix has 
        been performed prior to calling this function by calling normalize_f.
    out : ndarray, optional
        Output array
        
    Returns
    -------
    fvec : ndarray
        Field vector.
    """
    if normalize_fmat == True:
        fmat = normalize_f(fmat)
    return dotmv(fmat, avec, out = out)

def field_transfer(F,f, **kwargs):
    return dotmv(F,asvec(f), **kwargs)


__all__ = ["alphaf","alphaffi","phase_mat", "fvec", "avec", "fvec2avec",
           "avec2fvec","f_iso","ffi_iso","layer_mat","poynting","intensity",
           "transfer4x4","transfer","transfer2x2","reflect",
           "layer_mat","system_mat","stack_mat","EHz"]

if __name__ == "__main__":
    import doctest
    #doctest.testmod()