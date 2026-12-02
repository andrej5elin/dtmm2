"""
Transfer Matrix Method
======================

The implementation is based on standard formulation of the 4x4 transfer matrix method.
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
vector that we call the m vector, and the correpsonding transfer matrix is named
the M matrix. You can also work with the full vector that we call the f vector

Field vectors describing the field are:
    
    m = (Ex,Hy,Ey,Hx)^T, 
       
    f = (Hz,Ex,Hy,Ey,Hx,Ez)^T
    
You can chose which state vectors to use using the 'flavor' parameter inside
the function calls, or setting a global variable

>>> set_tmm_flavor("f") # to work with the f field vectors
>>> set_tmm_flavor("m") # to work with the m field vector

Field matrices
++++++++++++++

The ordering in the state vectors inside the field matrix F is fully assured only
for isotropic and non-magnetic uniaxial systems:

Isotropic: F = [p+,p-,s+,s-] p : parallel, s : perpendicular polarization
Uniaxial:  F = [e+,e-,o+,o-] e : extraordinary, o : ordinary polarization

For any other case, only basic ordering is performed F = [+,-,+,-].

For non-magnetic systems, all field vectors are always normalized so that
size of the electric field vector (Ex,Ey,Ez) is one. For general case, the behavior
depends on the flavor setting. If one uses

>>> set_tmm_flavor("f") 

then the computed field matrices are always normalized, wheras with 

>>> set_tmm_flavor("m") 

this is not always true. Note that field vector normalization is not needed for 
transfer matrices. For cover matrices, on the other hand, the normalization is
defined by

>>> set_tmm_norm("default") 

which normalizes with the field intensity as explained in [1]. With 

>>> set_tmm_norm("fresnel") 

we normalize the electric field vector (Ex,Ey,Ez), which is useful for Fresnel
amplitude transmission calculation, for instance. 
    
Field vector creation/conversion functions
++++++++++++++++++++++++++++++++++++++++++

* :func:`.amplitude_vector`for setting the amplitude vectors 
* :func:`.field_vector` for setting the field vectors 
* :func:`.asvec` for field vector or scattering vector slicing
* :func:`.asmat` for field matrix  or scattering vector slicing
* :func:`.amplitude2field` for amplitude to field conversion.
* :func:`.field2amplitude` for field to amplitude conversion.

Field eigensystems
++++++++++++++++++

* :func:`.auxiliary_matrix` computes the auxiliary matrix 
* :func:`.eigensystem` computes eigensystem from the auxiliary matrix or material parameters
* :func:`.eigenvalues` computes eigenvalues from the auxiliary matrix or material parameters
* :func:`.eigenvalues_aux` computes eigenvalues and the auxiliary matrix from material parameters
* :func:`.cover_matrix` computes the field matrix to be used as an input or output material.
* :func:`.beam_matrix` computes the beam matrix to be used as an input or output material.

Transfer matrices nad matrix operations
+++++++++++++++++++++++++++++++++++++++

* :func:`.transfer_matrix` for layer matrix calculation Mi
* :func:`.multiply_matrices` for matrix multiplication M = M1.M2.M3....
* :func:`.system_matrix` for system matrix calculation Fi^-1.M.Ff
* :func:`.matmul` for a matrix - matrix product
* :func:`.matvec` for a matrix - vector dot product

Transmission/reflection calculation 
+++++++++++++++++++++++++++++++++++

* :func:`.scattering_matrix`
* :func:`.scatter_amplitudes` to compute amplitudes

Intensity and Poynting
++++++++++++++++++++++

* :func:`.poynting_vector` full Poynting vector - requires full field vector f
* :func:`.poynting_z` the z component of the Poynting vector.
* :func:`.field_intensity` the absolute value of the poyting_z.
* :func:`.amplitude_intensity` the square absolute of the amplitude vector
* :func:`.jones_intensity` the square absolute of the jones vector

"""

from __future__ import absolute_import, print_function, division

from dtmm2.conf import NCDTYPE,NFDTYPE, CDTYPE, FDTYPE, NUMBA_TARGET, \
                        NUMBA_CACHE, NUMBA_FASTMATH

# make these a part of tmm module
#from dtmm2.linalg import *
from dtmm2.linalg import inv, matvec, matmul, field_transfer
from dtmm2.print_tools import print_progress
from dtmm2._tmm import eigenvectors

# make the rest in a namespace
from dtmm2 import linalg
import dtmm2.rotation as rotation
import numpy as np
import numba as nb

# import private stuff
from dtmm2._linalg import _vecnorm2

from dtmm2._tmm import _auxiliary_matrix_eps_vec,_auxiliary_matrix_eps_mu_vec,\
    _auxiliary_matrix_general_vec, _phase_matrix_vec, _eig_vec,\
    _series_field_transfer_matrix,_eigenvalues_field_transfer_matrix,\
    _epsilon_eigensystem_vec, _isotropic_eigensystem_vec, _beam_matrix_vec,\
        _field_eigenvalues_vec,_eigvals_vec,_isotropic_eigenvalues_vec,\
            _eigenvalues_aux_vec, _isotropic_eigenvalues_aux_vec,\
            _poynting_vector_vec, _poynting_z, _field_intensity,_normalize_field_matrix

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

#: default TMM settings
TMM_SETTINGS = {"direction" : "->",
                "flavor" : "m",
                "norm" : "default"}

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

from typing import Callable, TypeVar, ParamSpec

P = ParamSpec("P")
T = TypeVar("T")

def copy_numba_doctstring(wrapper: Callable[P, T]):
    """An implementation of functools.wraps."""
    def decorator(func: Callable) -> Callable[P, T]:
        if func.__doc__ :
            func.__doc__ =  func.__doc__ + wrapper.__class__.__doc__
        else:
            func.__doc__ =  wrapper.__doc__ + "\n"+ wrapper.__class__.__doc__
        return func

    return decorator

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
        raise ValueError("Transfer matrix flavor should be either 'm' or 'f'")
    return old

def get_tmm_flavor():
    """Returns field vector flavor."""
    return TMM_SETTINGS["flavor"]

def set_tmm_field_norm(s):
    """Sets desired normalization of the field vectors. This only affects
    how cover matrices are normalized. Choose 'fresnel' to force normalization
    of field vectors with respect to the electric field amplitude.
    """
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
        
def asmat(mat, flavor = None, copy = False):
    """Convert the input to a matrix with a specified flavor. If input is already
    in the required form and has a proper dtype, no copy is being made, and a
    view into the array is returned.
    
    Parameters
    ----------
    mat : (...,6,4) or (...,4,4) ndarray
        Input field matrix (or scattering matrix) array
    flavor : str, optional
        A single character or a combination of a character and '+' or '-':
            'f','f+','f-' : column vectors f, f+ or f- (needs a 6x4 matrix)
            'm','m+','m-' : column vectors m, m+ or m-
            'z','z+','z-' : column vectors z, z+ or z- (needs a 6x4 matrix)
            's+','s-' : scattering matrices S+,S- from a 4x4 S matrix 
            't+','t-' : transmission coefficients matrices t+,t- from a 4x4 S matrix 
            'r+','r-' : reflection coefficients matrices t+,t- from a 4x4 S matrix 
            't': S[0::2,:] forward propagating part of S
            'r': S[1::2,:] back propagating part of S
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
    
    if mat.ndim < 2 or mat.shape[-2:] not in ((6,4),(4,4)):
        raise ValueError("Invalid input matrix")
    
    if flavor is None:
        return mat.copy() if copy else mat
    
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
    """A shortehand for 
    >>> asmat(fmat,"f")
    """
    return asmat(fmat,"f", copy)
        
def asmmat(fmat, copy = False):
    """A shortehand for 
    >>> asmat(fmat,"m")
    """
    return asmat(fmat,"m",copy)
    
def aszmat(fmat, copy = False):
    """A shortehand for 
    >>> asmat(fmat,"z")
    """
    return asmat(fmat,"z",copy)
    
def asvec(vec, flavor = None, copy = False):
    """Returns a view (or copy) of the input field, amplitude or scattering vector.
    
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
            'a+','a-' : amplitude vector a+ or a- view of a
            's+','s-' : scattering vector s+ or s- view of s 
            'j+','j-' : jones vector j+ or j- view of j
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
    
    # make sure vector is of proper shape
    if vec.ndim < 1 or vec.shape[-1] not in (6,4):
        raise ValueError("Invalid input array")
        
    # no transform, just return or copy
    if flavor is None:
        return vec.copy() if copy else vec
    
    if flavor.startswith("f") or flavor.startswith("z"):
        # input must be length 6
        allowed_shapes = (6,)
    elif flavor.startswith("m") or flavor.startswith("h") or flavor.startswith("e"):
        allowed_shapes = (6,4)
    else:
        #input must be length 4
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
            
    if flavor in ("f","m","a","z","s","j"):
        return vec
    elif flavor in ("a+","m+","s+","j+","+"):
        return vec[...,::2]
    elif flavor in ("a-","m-","s-","j-","-"):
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
    """A shortehand for 
    >>> asvec(fvec,"f")
    """    
    return asvec(fvec, "f", copy)     
 
def aszvec(fvec, copy = False):
    """A shortehand for 
    >>> asvec(fvec,"z")
    """    
    return asvec(fvec, "z", copy)   
 
def asmvec(fvec, copy = False):
    """A shortehand for 
    >>> asvec(fvec,"m")
    """    
    return asvec(fvec, "m", copy)

def asevec(fvec, copy = False):
    """A shortehand for 
    >>> asvec(fvec,"e")
    """  
    return asvec(fvec, "e", copy)

def ashvec(fvec, copy = False):
    """A shortehand for 
    >>> asvec(fvec,"h")
    """  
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
        The plane wave beta parameter (size of the propagation vector).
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
        Either 'm' or 'f'. If set to 'f', it returns a matrix of shape 
        6x4, where the inner 4x4 matrix describes the usual L matrix, while the
        first row and last rows are the rows of Pz matrix (Eq. 19). By default,
        the setting is read from  :func:`get_tmm_flavor`
    out : ndarray, optional
        Output array. 
       
    Returns
    -------
    out : ndarray
        A (...,6,4) or (...,4,4) output array. 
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

def eigensystem(*args, **kwargs):
    """Computes eigenvalues and eigenvectors (the field matrix) from either the
    the auxiliary matrix: 
    
    >>> aux = auxiliary_matrix(...)
    >>> alpha, F = eigensystem(aux) 
    
    or from the material parameters (anisotropic case):
        
    >>> alpha, F = eigensystem(beta = 0.2, epsilon = (2,2,2))
    
    or for the isotropic case:
        
    >>> alpha, F = eigensystem(n = 1.5)    
    
    See functions :func:`general_eigensystem`, :func:`epsilon_eigensystem`, or
    :func:`isotropic_eigensystem`for details on parameters.
    """
    if len(args) == 0:
        # we do not have the auxiliary matrix in args
        if "n" in kwargs:
            return isotropic_eigensystem(**kwargs)
        else:    
            return epsilon_eigensystem(**kwargs)
    else:
        # we have the auxiliary matrix in args
        return general_eigensystem(*args,**kwargs)
    
def eigensystem_inv(*args,**kwargs):
    """Same as :func:`eigensystem`, while returning also the inverse matrix.
    Equivalnet to:
        
    >>> a,f = eigensystem(...)
    >>> a,f,fi = a,f,inv(f)
    
    See :func:`eigensystem` for details.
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
    """Computes eigenvalues from either the the auxiliary matrix: 
    
    >>> aux = auxiliary_matrix(...)
    >>> alpha = eigenvalues(aux) 
    
    or from the material parameters:
        
    >>> alpha = eigenvalues(beta = 0.2, epsilon = (2,2,2))
    
    See functions :func:`general_eigenvalues` and :func:`epsilon_eigenvalues` for
    usage details.
    """
    if len(args) == 0:
        if "n" in kwargs:
            return isotropic_eigenvalues(**kwargs)
        else:
            return epsilon_eigenvalues(**kwargs)  
    else:
        return general_eigenvalues(*args,**kwargs)

def eigenvalues_aux(*args,**kwargs):
    """Same as :func:`eigenvalues`, while returning also the auxiliary matrix.
    See :func:`eigenvalues` for details.
    
    Returns
    -------
    eigvals, aux : ndarray, ndarray
        Eigenvalues vector and the auxiliary matrix.
    """
    if len(args) == 0:
        # we do not have the auxiliary matrix in args
        if "n" in kwargs:
            return isotropic_eigenvalues_aux(**kwargs)
        else:
            return epsilon_eigenvalues_aux(**kwargs)  
    else:
        # we have the auxiliary matrix in args
        out = kwargs.pop("out", None)
        if out is not None:
            raise ValueError("Specifying output array out is not supported")
        alpha = general_eigenvalues(*args,**kwargs)
        return alpha, args[0]

@copy_numba_doctstring(_eig_vec)    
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
    
    The method used to compute the eigensystem is that of np.linalg.eig.
    
    Parameters
    ----------
    aux : (...,6,4) or (...,4,4) ndarray
        Auxiliary matrix L. Can be a 4x4 or a 6x4 matrix.
    flavor : str, optional
        Output flavor, either 'm' or 'f'. If not set, flavor is determined
        from get_tmm_flavor()
    kwargs : extra gufunc keyword arguments
        Additional keyword arguments passed to the underlying numba gufunc. See text below
        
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

@copy_numba_doctstring(_eigvals_vec) 
def general_eigenvalues(aux,**kwargs):
    """Computes the eigenvalues from the auxiliary matrix.

    Parameters
    ----------
    aux : (...,6,4) or (...,4,4) ndarray
        Auxiliary matrix L. Can be a 4x4 or a 6x4 matrix.
    kwargs : extra gufunc keyword arguments
        Additional keyword arguments passed to the underlying numba gufunc.
        
    Returns
    -------
    alpha : ndarray
        An eigenvalue (alpha) vector of shape (...,4).
    
    """
    alpha = _eigvals_vec(aux,**kwargs)
    return alpha

@copy_numba_doctstring(_isotropic_eigensystem_vec)
def isotropic_eigensystem(beta = None, phi = None, n = 1, mu = None, flavor = None, **kwargs):
    """Computes the eigensystem assuming isotropic symmetry. Instead of the epsilon,
    here we define the complex refractive index. Additionaly, you can provide the 
    permeability mu. 
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    beta : float
        The plane wave beta parameter (size of the propagation vector).
    phi : float, optional
        Orientation of the refraction plane with respect to the x axis.
    n : complex, optional
        The refracitve index
    mu : complex, optional
        The permeability constant.   
    flavor : str, optional
        Either 'm' or 'f'. If set to 'f', it returns a matrix of shape 
        6x4, where the inner 4x4 matrix describes the usual L matrix, while the
        first row and last rows are the rows of Pz matrix (Eq. 19). By default,
        the setting is read from  :func:`get_tmm_flavor`
    kwargs : additional keyword arguments passed to numba gufunc. See below.
    
    Returns
    -------
    egvals,F: ndarray, ndarray
        The eigenvalues and the eigenvector field matrix.
    """
    if n is not None:
        if mu is None:
            mu = 1.
        epsilon = n**2/mu
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    rv = rotation.rotation_vector2(phi)    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    a, f  = _isotropic_eigensystem_vec(beta,phi,rv,epsilon,mu,_dummy_array,**kwargs)
    return a, asmat(f,flavor = flavor)

@copy_numba_doctstring(_isotropic_eigenvalues_vec)
def isotropic_eigenvalues(beta = None, phi = None, n = 1, mu = None, **kwargs):
    """Computes the eigenvalues assuming isotropic symmetry. Instead of the epsilon,
    here we define the complex refractive index. Additionaly, you can provide the 
    permeability mu. 
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    beta : float
        The plane wave beta parameter (size of the propagation vector).
    phi : float, optional
        Orientation of the refraction plane with respect to the x axis.
    n : complex, optional
        The refracitve index
    mu : complex, optional
        The permeability constant.   
    kwargs : additional keyword arguments passed to numba gufunc. See below.
    
    Returns
    -------
    egvals : ndarray
        The eigenvalues 
    """
    if mu is None:
        mu = 1.
    epsilon = n**2/mu  
    beta, phi = _default_beta_phi(beta,phi)
    return _isotropic_eigenvalues_vec(beta,phi,epsilon,mu,_dummy_array44,**kwargs)

@copy_numba_doctstring(_epsilon_eigensystem_vec)    
def epsilon_eigensystem(beta = None, phi = None,  epsilon = None, angles = None, flavor = None, symmetry = "auto", **kwargs):
    """Computes alpha and field arrays (eigen values and eigen vectors arrays)
    using algebraic functions, assuming non-magnetic system.
    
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
    symmetry : str, optional
        Either 'auto' - to determne computation method automatically from the
        provided epsilon tensor. You can set 'isotropic', 'uniaxial' or 'biaxial' 
        to assume a specific symmetry of the material. When set to 'isotropic' 
        eps = eps_zz is assumed. When set to 'uniaxial', eps_o = eps_xx and
        eps_e = eps_xx is assumed. The rest of the components of the dielectric 
        tensor are silently ignored, even if they are non-zero. 
    kwargs : additional keyword arguments passed to numba gufunc. See text below.
           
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
    """Same as :func:`epsilon_eigensystem`, while returning only the eigenvalues.
    See :func:`epsilon_eigensystem` for details.
    """

    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[symmetry]
    epsv, epsa = _default_epsilon_angles(epsilon, angles)
    out  = _field_eigenvalues_vec(case,beta,phi,epsv,epsa,_dummy_array,**kwargs)
    return out

def epsilon_eigenvalues_aux(beta = None, phi = None,  epsilon = None, angles = None, flavor = None, symmetry = "auto", **kwargs):
    """Same as :func:`epsilon_eigenvalues`, while returning also the auxiliary matrix.
    See :func:`epsilon_eigevalues` for details.
    """
    
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44 
    epsv, epsa = _default_epsilon_angles(epsilon, angles)
    
    case = AVAILABLE_FIELD_EIGENSYSTEM_METHODS[symmetry]
    out = _eigenvalues_aux_vec(case,beta,phi,epsv,epsa,_dummy_array,**kwargs)
    
    return out

def isotropic_eigenvalues_aux(beta = None, phi = None,  n = 1, mu = None, flavor = None, **kwargs):
    
    if flavor is None:
        flavor = get_tmm_flavor()    
        
    beta, phi = _default_beta_phi(beta,phi)
    
    if mu is None:
        mu = 1.
    epsilon = n**2/mu  
    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44 
    
    out = _isotropic_eigenvalues_aux_vec(beta,phi,epsilon,mu,_dummy_array,**kwargs)
    
    return out
    
def cover_matrix(*args,**kwargs):
    """Returns the cover matrix. It returns the normalized field matrix obtained
    using :func:`field_matrix`. See :func:`.field_matrix` for details.
    """
    out = field_matrix(*args,**kwargs)
    
    normalize = True if get_tmm_field_norm() == "default" else False
    if normalize == True:
        # intensity normalization
        normalize_field_matrix(out,out = out)
        
    return out

def beam_matrix(beta = None, phi = None, n = 1, mu = None, flavor = None, out = None):
    """Computes the beam matrix. This is effectively the cover matrix that operates
    on the four-component Jones vector instead of the amplitude vector.
    
    Note that the beam matrix must be defined using the refractive index, instead
    of the permitivity tensor.
    
    Broadcasting rules apply.
    """
    if n is not None:
        if mu is None:
            mu = 1.
        epsilon = n**2/mu
    if flavor is None:
        flavor = get_tmm_flavor()    
    beta, phi = _default_beta_phi(beta,phi)
    rv = rotation.rotation_vector2(phi)    
    _dummy_array = _dummy_array64 if flavor.startswith("f") else _dummy_array44
    f  = _beam_matrix_vec(beta,phi,rv,epsilon,mu,_dummy_array, out)
    return asmat(f,flavor = flavor)

def field_matrix(*args,**kwargs):
    """A convenience function. Computes the eigenststem, but returns only the field matrix.
    See :func:`eigensystem` for details."""
    out = kwargs.pop("out",None)
    if out is not None:
        kwargs["out"] = (None,out)
    _, f = eigensystem(*args,**kwargs)
    return f

@nb.vectorize([NCDTYPE(NFDTYPE,NCDTYPE)], target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                                   
def _alpha_scalar_vec(beta,n):
    return np.sqrt(n**2-beta**2)

def alpha_scalar(beta = 0, n = 1, **kwargs):
    """Computes the propagaton constant alpha for isotropic system.
    This is equivalent to:
    
    >>> np.sqrt(n**2-beta**2)
    
    Broadcasting rules apply.
    
    Parameters
    ----------
    beta : float
        The beta parameter
    n : complex
        Complex refractive index.
        
    Returns
    -------
    alpha : ndarray
        Complex propagation constant.
    """
    return _alpha_scalar_vec(beta,n,**kwargs)

def transfer_matrix(kd, *matrices, method = None, **kwargs):
    """Computes field transfer matrix M.
    
    The computation is performed using either analytical approach
    from the field matrix (Eq 12. [1]) or the eigenvalues and the auxiliary matrix.
    as explaned in [3], or using a numerical approach from the auxiliary matrix
    (Eq. 26) [1]. 
    
    The choice of the method is set by the 'method' argument.
    
    Whether we compute forward or backward transform is defined by the
    :func:`set_transfer_direction` 
    
    Parameters
    ----------
    
    kd : float
        The relative phase propagation distance (wavenumber k times distance d)
    matrices: [(ndarray,ndarray)] or [ndarray,...]
        Input depends on the method selection. For 'eigensystem' method, matrices
        should constist of either a single element [(alpha, F)] or [(alpha, F, Fi)] 
        as returned from :func:`eigensystem`, or two or three individual 
        arrays: [alpha, F] or [alpha, F, Fi]. For the 'eigenvaules' method, 
        matrices should consist of [(alpha, L)] or [alpha, L], as returned 
        from :func:`eigenvalues_aux`. For the 'numerical' method, matrices is 
        the auxiliary matrix.
    method : str, optional
        Either 'eigensystem', 'eigenvalues' or 'numerical'
    **kwargs : aditional parameter passed to the relevant functions.
        For the "numerical" method, the function accepts 'order' kwarg, that 
        defines the order of series expansion. 
        
    Returns
    -------
    out : ndarray
        The field transfer matrix M 
        
    Examples
    --------
    
    First set transform direction:
    
    >>> tmm.set_transfer_direction("->") # forward transform
    >>> tmm.set_transfer_direction("<-") # backward transform
    
    Perform calculation:
    
    >>> alpha, F = tmm.eigensystem(...)
    >>> M = transfer_matrix(1,alpha,F)    
    >>> eig = eigensystem(,,,)
    >>> M = transfer_matrix(1,eig) # a shorthand
    
    or
    
    >>> aux = auxiliary_matrix(...)
    >>> M = transfer_matrix(0.1,aux, method = "numerical", order = 2) 

    or
    
    >>> eigvals, L = eigenvalues_aux(...)
    >>> M = transfer_matrix(0.1,eigvals, L, method = "eigenvalues") 
    
    """
    if len(matrices)> 0 and method is None:
        raise ValueError("You must provide the 'method' argument")
    elif method is None:
        # default method 
        method = "eigenvalues" 
    
    if method in ("eigensystem",):
        out = kwargs.pop("out",None)
        if len(matrices) == 1:
            matrices = matrices[0]
            if len(kwargs)>0:
                raise ValueError("Invalid usage of kwargs")
        elif len(matrices) == 0:
            matrices = eigensystem(**kwargs)
            
        if len(matrices) == 3:
            alpha, F, Fi = matrices
        elif len(matrices) == 2:
            alpha, F = matrices
            Fi = inv(asmmat(F))
        else:
            raise ValueError("No valid input matrices.")

        phi = phase_matrix(alpha, kd)
        
        return linalg.dotmdm(F,phi,Fi, out = out)
    
    elif method in ("eigenvalues",):
        out = kwargs.pop("out",None)
        if len(matrices) == 1:      
            matrices = matrices[0]
            if len(kwargs)>0:
                raise ValueError("Invalid usage of kwargs")
        elif len(matrices) == 0:
            matrices  = eigenvalues_aux(**kwargs) 
            
        if len(matrices) == 2:
            alpha, L = matrices                
            kwargs = {"out" : out} if out is not None else {}
            return _eigenvalues_field_transfer_matrix(kd, alpha, L, **kwargs)
        else:
            raise ValueError("Input must be a valid eigenvalue matrix and the auxiliary matrix.")            

    elif method in ("numerical",):
        order = kwargs.pop("order",2)
        out = kwargs.pop("out",None)
        if len(matrices) == 1:
            L, = matrices
            if len(kwargs)>0:
                raise ValueError("Invalid usage of kwargs")
        elif len(matrices) == 0:
            L = auxiliary_matrix(**kwargs)
        else:
            raise ValueError("Input must be a valid auxiliary matrix.")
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
    
def multiply_matrices(*args):
    """Perform matrix multiplication according to Eq. 21 or Eq 22 [1]. That is,
    For forward transform it performs Mn...M2.M1, for backward transform, it
    performs M1.M2...Mn. Use :func:`set_tmm_direction` to define transform direction.
    
    Parameters
    ----------
    matrices : iterable
        Any kind of iterable object that yields (...6,4) or (...,4,4) matrices
        ordered as [M1,M2,M3...,Mn], where M1 is at the input side of thestack
        and Mn is at the output side of the stack
    *matrices : ndarrays
        Any number of input matrices M1, M2 ... Mn.
        
    Returns
    -------
    out : ndarray
        Output (...6,4) or (...,4,4) transfer matrix
    """   
    if len(args) == 1:
        matrices = args[0]
    else:
        matrices = args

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
            _out = linalg.dotmm(IDENTITY_MATRIX, IDENTITY_MATRIX) 
        else:
            _a = asmmat(_a)
            if reverse:
                _out = linalg.dotmm(_out,_a)
            else:
                _out = linalg.dotmm(_a,_out)
        _a = a
        if not reverse:
            a64 = a
        
    if a64 is not None:
        # only the last (or first) matrix is allowed to be 6x4,     
        _out = linalg.dotmm(a64,_out)
    
        return _out
        
@nb.vectorize([NCDTYPE(NCDTYPE,NFDTYPE)], target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)                                                                   
def phase_scalar(alpha,kd):
    return np.exp(NCDTYPE(1j)*kd*alpha)
                       
def phase_matrix(alpha, kd, out = None):
    """Computes a diagonal matrix from eigenvalue matrix alpha 
    and wavenumber times layer thickness. 
    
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
            return linalg.dotmm(fmat,fmati)
        else:
            return linalg.dotmdm(fmat,d,fmati)
    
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
            return linalg.dotmm(fmat,fmati)
        else:
            return linalg.dotmdm(fmat,d,fmati)
    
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
        return linalg.dotmm(dmat,fmati)  
    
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
            return linalg.dotmm(zmat,fmati)
        else:
            return linalg.dotmdm(zmat,d,fmati)
        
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
            fmatin = cover_matrix(n=1)
            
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
        out = linalg.dotmm(fmatini,cmat,out = out)
        return linalg.dotmm(out,fmatout,out = out)
    else:
        return linalg.dotmm(fmatini,fmatout,out = out)
          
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
        
    return linalg.dotmm(asmat(m1,f1),asmat(m2,f2), out = out)

def gain_matrix(A, out = None):
    if out is None:
        out = np.zeros_like(A)
    if get_tmm_direction() == "->":
        out[...,:,1::2] = -A[...,:,1::2]
        out[...,:,0::2] = 0
        out[...,0,0] = 1.
        out[...,2,2] = 1.
        return inv(out, out = out)
    else:
        out[...,0::2] = -A[...,0::2]
        out[...,1::2] = 0.
        out[...,1,1] = 1.
        out[...,3,3] = 1.
        return inv(out, out = out)        

def scatter_amplitudes(S, ai, af = None, s = None, overwrite_x = False):
    """Performs amplitude scattering. This function first computes the input
    scatering vector si, computes the output scattering vactor sf, adds additional 
    scattering field s (if present), and converts back to amplitudes ai and af:
    
    ai, af -> si
    sf = S.si + s
    sf -> ai, af
    
    Parameters
    ----------
    S : ndarray
        Scattering matrix as obtaind from :func:`scattering_matrix``
    ai : ndarray
        Input amplitude vector 
    ai : ndarray, optional
        Ouptut amplitude vector 
    s : ndarray, optional
        If specified, this vector is added to the scattering result.
    overwrite_x : bool, optional
        Set this to True if we are allowed to overwrite inputs and perform a
        in-place transform.
    
    Returns
    -------
    ai, af : ndarray, ndarray
        Modified input and ouptut amplitude vectors.

    """
    ai = np.asarray(ai)
    if af is None:
        af = np.zeros_like(ai)
    else:
        af = np.asarray(af)
        #asvec(af,"a-")[...] = 0. # initiate back propagating part to zero
    
    # determine output array shapes
    shape = np.broadcast_shapes(S.shape[:-1],ai.shape,af.shape)
    
    # create outputs, or use existing arrays
    if ai.shape != shape or overwrite_x != True:
        _ai = np.zeros(shape, dtype = ai.dtype)
        asvec(_ai,"a+")[...] = asvec(ai,"a+")
        ai = _ai
        
    if af.shape != shape or overwrite_x != True:
        _af = np.zeros(shape, dtype = af.dtype)
        asvec(_af,"a-")[...] = asvec(af,"a-")
        af = _af  
        
    #perform scattering 
    aip = asvec(ai,"a+")
    aim = asvec(ai,"a-")
    
    afp = asvec(af,"a+")
    afm = asvec(af,"a-")
    
    rp = asmat(S,"r+")
    rm = asmat(S,"r-")
    tp = asmat(S,"t+")
    tm = asmat(S,"t-")
    
    linalg.dotmv(rp,aip,aim)
    aim += linalg.dotmv(tm,afm)

    linalg.dotmv(rm,afm,afp)
    afp += linalg.dotmv(tp,aip)  
    
    if s is not None:
        aim += asvec(s,"s-") 
        afp += asvec(s,"s+")

    return ai, af

def scatter_amplitudes2(S, ai, s = None, overwrite_x = False):
    """Performs amplitude scattering. This function first computes the input
    scatering vector si, computes the output scattering vactor sf, adds additional 
    scattering field s (if present), and converts back to amplitudes ai and af:
    
    ai, af -> si
    sf = S.si + s
    sf -> ai, af
    
    Parameters
    ----------
    S : ndarray
        Scattering matrix as obtaind from :func:`scattering_matrix``
    ai : ndarray
        Input amplitude vector 
    ai : ndarray, optional
        Ouptut amplitude vector 
    s : ndarray, optional
        If specified, this vector is added to the scattering result.
    overwrite_x : bool, optional
        Set this to True if we are allowed to overwrite inputs and perform a
        in-place transform.
    
    Returns
    -------
    ai, af : ndarray, ndarray
        Modified input and ouptut amplitude vectors.

    """
    si = np.zeros_like(ai)
    si[...,0::2] = ai[...,0::2]
    
    sf = matvec(S,si) + s
    ai[...,1::2] = sf[...,1::2]
    af = np.zeros_like(ai)
    af[...,0::2] = sf[...,0::2]
    return ai,af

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
        linalg.inv(asmat(S,"t-"), out = tm)
        linalg.dotmm(asmat(S,"r-"),tm, out = rm)
        rp[...] = 0
    else:
        tm[...] = asmat(S,"t-")
        linalg.inv(asmat(S,"t+"), out = tp)
        linalg.dotmm(asmat(S,"r+"),tp, out = rp)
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
        linalg.dotmm(t,Fi_i, out = t)
        return linalg.dotmm(Ff,t, out = out)
    else:
        linalg.dotmm(t,Ff_i, out = t)
        return linalg.dotmm(Fi,t, out = out)  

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
        linalg.dotmm(r,Fi_i, out = r)
        return linalg.dotmm(Fi,r, out = out)
    else:
        linalg.dotmm(r,Ff_i, out = r)
        return linalg.dotmm(Ff,r, out = out)  
    
@copy_numba_doctstring(_poynting_vector_vec)
def poynting_vector(f, **kwargs):
    """Computes the poyting vector from an input 6-component field vector.

    Parameters
    ----------
    f : ndarray
        A (...,6) field vector.
    kwargs : additional keyword arguments passed to the numba gufunc. See below
       for details.
       
    Returns : ndarray 
        A complex value or an array.
        
    """
    e = asevec(f)
    h = ashvec(f)
    return _poynting_vector_vec(e,h,**kwargs)

#poynting_vector.__doc__ =  poynting_vector.__doc__ + _poynting_vector_vec.__doc__  

@nb.guvectorize([(NCDTYPE[:], NCDTYPE[:])],
                    "(n)->()", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)       
def poynting_z(f, out):
    """Calculates the z component of the poynting vector from the field vector
    
    Parameters
    ----------
    x : ndarray
        Field vector array of shape (...,4) or (...,6).
        
    Results
    -------
    poynting : ndarray
        The z component of the poynting vector.
        
    """
    if f.shape[0] in (4,6):
        raise ValueError("Invalid input vector shape")
    if len(f) == 6:
        f = f[1:5]
    out[0] = _poynting_z(f)

@nb.guvectorize([(NCDTYPE[:], NFDTYPE[:])],
                    "(n)->()", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)           
def field_intensity(f,out):
    """Calculates the absolute value of the real part of poynting_z. 
    
    Parameters
    ----------
    x : ndarray
        Field vector array of shape (...,4) or (...,6).
        
    Results
    -------
    out : ndarray or float
        The z component of the poynting vector.
        
    """
    if f.shape[0] in (4,6):
        raise ValueError("Invalid input vector shape")
    if len(f) == 6:
        f = f[1:5]
    out[0] = _field_intensity(f)
    
@nb.guvectorize([(NCDTYPE[:], NFDTYPE[:])],
                    "(n)->()", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)           
def amplitude_intensity(a,out):
    """Calculates the absolute square value of the amplitude vector. Input vector
    must be of shape (...,4) or (...,2). 
    
    For a size two vector input is assumed to be of the usual Jones vector form, 
    and we compute |j[0]|**2 + |j[1]|**2. 
    
    If input is a four component vector, we compute |j[0] + j[1]|**2 + |j[2] + j[3]|**2. 
        
    Parameters
    ----------
    x : ndarray
        Amplitude vector array of shape (...,2) or (...,4).
        
    Returns
    -------
    out : ndarray or float
        The intesnity.
        
    """
    if a.shape[0] not in (4,2):
        raise ValueError("Invalid input vector shape")
    if len(a) == 4:
        out[0] = _vecnorm2(a[::2] + a[1::2])
    else:
        out[0] = _vecnorm2(a) 
        
@nb.guvectorize([(NCDTYPE[:], NFDTYPE[:])],
                    "(n)->()", target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)           
def jones_intensity(j,out):
    """Calculates the absolute square value of the jones vector. Input vector
    must be of shape (...,2). For a given input vector 
    
    Returns |j[...,0]|**2 + |j[...,1]|**2. 
    
        
    Parameters
    ----------
    x : ndarray
        Jones vector array of shape (...,2) 
        
    Returns
    -------
    out : ndarray or float
        The intesnity.
        
    """
    if j.shape[0] not in (2,):
        raise ValueError("Invalid input vector shape")
    out[0] = _vecnorm2(j) 
        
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
    _normalize_field_matrix(fmat, out)
    
class EigenSpace(object):
    def __init__(self,*args,**kwargs):
        self.F = cover_matrix(*args,**kwargs)
        self.Fi = inv(asmmat(self.F))
        
    def convert(self, f, **kwargs):
        return linalg.dotmv4(self.Fi,asmvec(f),**kwargs)
    
    def inv(self,a,**kwargs):
        return matvec(self.F,a,**kwargs)
    
    def __call__(self,f,**kwargs):
        return self.convert(f,**kwargs)
    
class JonesSpace(EigenSpace):
    def __init__(self,*args,**kwargs):
        self.F = beam_matrix(*args,**kwargs)
        self.Fi = inv(asmmat(self.F))
        
class FieldPropagator(object):
    def __init__(self,*args,**kwargs):
        self.alpha,self.L = eigenvalues_aux(*args,**kwargs)
        
    def convert(self, kd, f, **kwargs):
        M = transfer_matrix(kd, self.alpha,self.L, method = "eigenvalues")
        return linalg.dotmv4(M,f,**kwargs)
    
    def inv(self,kd,a,**kwargs):
        M = transfer_matrix(-kd, self.alpha,self.L, method = "eigenvalues")
        return matvec(M,a,**kwargs)
    
    def __call__(self,kd,f,**kwargs):
        return self.convert(kd,f,**kwargs)
    
class TMM():
    def __init__(self,beta = 0, phi = 0):
        self.beta, self.phi = 0  
        
    def _prepare_args(self, args, kwargs):
        if kwargs.pop("beta",None) is not None:
            raise ValueError("Invalid argument 'beta'")
        if kwargs.pop("phi",None) is not None:
            raise ValueError("Invalid argument 'phi'")
        kwargs["beta"] = self.beta
        kwargs["phi"] = self.phi
        return args, kwargs
        
    def eigensystem(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return eigensystem(*args,**kwargs)

    def eigensystem_inv(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return eigensystem_inv(*args,**kwargs)      
    
    def eigenvalues(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return eigenvalues(*args,**kwargs)
    
    def eigenvalues_aux(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return eigenvalues_aux(*args,**kwargs)  
    
    def cover_matrix(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return cover_matrix(*args,**kwargs)
    
    def beam_matrix(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return beam_matrix(*args, **kwargs)   
    
    def transfer_matrix(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return transfer_matrix(*args, **kwargs)     

    def auxiliary_matrix(self, *args,**kwargs):
        args, kwargs = self._prepare_args(args,kwargs)
        return auxiliary_matrix(*args, **kwargs)       
    
class Layer():
    def __init__(self,n = None, epsilon = None, mu = None, rho = None, rho_prime = None):
        self.n, self.epsilon = n, epsilon 
        self.mu, self.rho, self.rho_prime = mu, rho, rho_prime
        
        
        
    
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
    b = np.broadcast(asmvec(fvecin)[..., None],rmat[...,0:4,0:4], asmmat(fmatin), asmmat(fmatout))
    
    if asmvec(fvecin).shape != b.shape[:-1]:
        raise ValueError("Input field vector should have shape of {}".format(b.shape[:-1]))
    if fvecout is not None and asvec(fvecout).shape != b.shape[:-1]:
        raise ValueError("Output field vector should have shape of {}".format(b.shape[:-1]))
    if fmatini is None:
        if fmatin is None:
            fmatin = cover_matrix(n=1)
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
        
    avec = linalg.dotmv(fmatini,asmvec(fvecin))
    
    
    a = np.zeros(b.shape[:-1], avec.dtype)
    a[...,0::2] = avec[...,0::2]
    avec = a.copy()#so that it broadcasts

    if gvecin is not None:
        gvecin = linalg.dotmv(fmatini,asmvec(gvecin))

    if gvecout is not None:
        gvecout = linalg.dotmv(fmatouti,asmvec(gvecout))

    if gvecin is not None:
        a[...,0::2] -= gvecin[...,0::2]
        

    if fvecout is not None:
        bvec = linalg.dotmv(fmatouti,asmvec(fvecout))
        a[...,1::2] = bvec[...,1::2] 
    else:
        bvec = np.zeros_like(avec)
        
    if gvecout is not None:
        a[...,1::2] -= gvecout[...,1::2]
        
    _out = linalg.dotmv(rmat,a)
    
    avec[...,1::2] = _out[...,1::2]
    bvec[...,::2] = _out[...,::2]
    
    if gvecin is not None:
        avec[...,1::2] += gvecin[...,1::2]

    if gvecout is not None:
        bvec[...,0::2] += gvecout[...,0::2]
        
    linalg.dotmv(fmatin,avec,out = fvecin)   
    return linalg.dotmv(fmatout,bvec,out = fvecout)
    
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
    return matvec(fmati,asmvec(fvec), out = out)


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
        fmat = normalize_field_matrix(fmat)
    return matvec(fmat, avec, out = out)


__all__ = []

if __name__ == "__main__":
    import doctest
    #doctest.testmod()