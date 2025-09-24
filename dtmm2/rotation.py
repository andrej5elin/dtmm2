"""Rotation matrices and conversion functions.

Rotation matrices
-----------------

:func:`rotation_matrix_z` : 3D rotation matrix around z.
:func:`rotation_matrix_x` : 3D rotation matrix around x.
:func:`rotation_matrix_y` : 3D rotation matrix around y.
:func:`rotation_matrix` : general 3D rotation matrix from Euler angles.
:func:`field_rotation_matrix` : rotation matrices for 4-component field vectors
:func:`beam_rotation_matrix` : rotation matrices for 4-component jones vectors
:func:`jones_rotation_matrix` : rotation matrices for 2-component jones vectors
:func:`rotation_vector` : 2D rotation vector.

Conversion functions
--------------------

:func:`rotate_diagonal_tensor` for 3D diagonal tensor rotation.
:func:`rotate_tensor` for 3D tensor rotation.
:func:`rotate_matrix` for 3D matrix rotation.
:func:`rotate_field_matrix` for 4x4 field matrix rotation
:func:`rotate_beam_matrix` for 4x4 beam matrix rotation
:func:`rotate_vector` for 3D vector rotation.
:func:`rotation_angles` Converts rotation matrix to Euler angles
"""

from __future__ import absolute_import, print_function, division

import numpy as np
from math import cos, sin
from numba import jit,njit

import numba as nb


from dtmm2.conf import NCDTYPE, NFDTYPE, NF32DTYPE, NF64DTYPE, NC64DTYPE,NC128DTYPE, \
       CDTYPE, FDTYPE, NUMBA_TARGET, NUMBA_CACHE, NUMBA_FASTMATH
       
from dtmm2._linalg import _dotmm4,_dotmm2

_dummy_array36 = np.empty((3,6),CDTYPE)
_dummy_array66 = np.empty((6,6),CDTYPE)
       
def rotation_vector(angle, out=None):
    """
    Converts the provided angle into a rotation vector (cos, sin).

    Parameters
    ----------
    angle : array
         Array containing the angle of rotation at different points in space
    out : array
        Rotation, represented as a 2D vector at every point in space

    Returns
    -------

    """
    # calculate rotations from angle
    c, s = np.cos(angle), np.sin(angle)

    # Create <out> if not provided
    if out is None:
        out = np.empty(shape=c.shape + (2,), dtype=FDTYPE)

    # Store values
    out[..., 0] = c
    out[..., 1] = s

    return out

rotation_vector2 = rotation_vector

def jones_rotation_matrix(angle, out = None):
    """Returns 2D rotation matrix.
    
    Numpy broadcasting rules apply.
    """
    c,s = np.cos(angle), np.sin(angle)
    if out is None:
        out = np.empty(shape = c.shape + (2,2), dtype = FDTYPE)
    out[...,0,0] = c
    out[...,1,1] = c
    out[...,0,1] = -s
    out[...,1,0] = s    
    return out

rotation_matrix2 = jones_rotation_matrix

def rotation_matrix_z(angle, out = None):
    """Calculates a rotation matrix for rotations around the z axis.
    
    Numpy broadcasting rules apply.
    """
    c,s = np.cos(angle), np.sin(angle)
    if out is None:
        out = np.zeros(shape = c.shape + (3,3), dtype = FDTYPE)
    out[...,0,0] = c
    out[...,0,1] = -s
    out[...,1,0] = s
    out[...,1,1] = c
    out[...,2,2] = 1.
    return out

def rotation_matrix_y(angle, out = None):
    """Calculates a rotation matrix for rotations around the y axis.
    
    Numpy broadcasting rules apply.
    """
    c,s = np.cos(angle), np.sin(angle)
    if out is None:
        out = np.zeros(shape = c.shape + (3,3), dtype = FDTYPE)
    out[...,0,0] = c
    out[...,0,2] = s
    out[...,1,1] = 1.
    out[...,2,0] = -s
    out[...,2,2] = c    
    return out

def rotation_matrix_x(angle, out = None):
    """Calculates a rotation matrix for rotations around the x axis.
    
    Numpy broadcasting rules apply.
    """
    c,s = np.cos(angle), np.sin(angle)
    if out is None:
        out = np.zeros(shape = c.shape + (3,3), dtype = FDTYPE)
    out[...,0,0] = 1.
    out[...,1,1] = c
    out[...,1,2] = -s
    out[...,2,1] = s
    out[...,2,2] = c    
    return out

def field_rotation_matrix(angle, out = None):
    """Fills rotation matrix values R' for rotation in field coordinates (Ex,Hy,Ey,Hx) 
    """
    c,s = np.cos(angle), np.sin(angle)
    if out is None:
        out = np.empty(shape = c.shape + (4,4), dtype = FDTYPE)
        
    out[...,0,0] = c
    out[...,1,1] = c
    out[...,2,2] = c
    out[...,3,3] = c
    out[...,0,2] = -s
    out[...,2,0] = s  
    out[...,1,3] = s
    out[...,3,1] = -s          
    return out

def beam_rotation_matrix(angle, out = None):
    """Fills rotation matrix values R for rotation in Jones coordinate (Jx+,Jx-,Jy+,Jy-) 
    """
    c,s = np.cos(angle), np.sin(angle)
    if out is None:
        out = np.empty(shape = c.shape + (4,4), dtype = FDTYPE)
        
    out[...,0,0] = c
    out[...,1,1] = c
    out[...,2,2] = c
    out[...,3,3] = c
    out[...,0,2] = -s
    out[...,2,0] = s  
    out[...,1,3] = -s
    out[...,3,1] = s          
    return out

@njit([(NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)    
def _rotate_field_columns(r,a,out):
    a0 = a[0,0]*r[0]-a[2,0]*r[1]
    a1 = a[0,1]*r[0]-a[2,1]*r[1]
    a2 = a[0,2]*r[0]-a[2,2]*r[1]
    a3 = a[0,3]*r[0]-a[2,3]*r[1] 

    b0 = a[1,0]*r[0]+a[3,0]*r[1]
    b1 = a[1,1]*r[0]+a[3,1]*r[1]
    b2 = a[1,2]*r[0]+a[3,2]*r[1]
    b3 = a[1,3]*r[0]+a[3,3]*r[1] 

    c0 = a[0,0]*r[1]+a[2,0]*r[0]
    c1 = a[0,1]*r[1]+a[2,1]*r[0]
    c2 = a[0,2]*r[1]+a[2,2]*r[0]
    c3 = a[0,3]*r[1]+a[2,3]*r[0] 
    
    d0 = -a[1,0]*r[1]+a[3,0]*r[0]
    d1 = -a[1,1]*r[1]+a[3,1]*r[0]
    d2 = -a[1,2]*r[1]+a[3,2]*r[0]
    d3 = -a[1,3]*r[1]+a[3,3]*r[0]   
 
    out[0,0] = a0
    out[0,1] = a1
    out[0,2] = a2
    out[0,3] = a3

    out[1,0] = b0
    out[1,1] = b1
    out[1,2] = b2
    out[1,3] = b3  

    out[2,0] = c0
    out[2,1] = c1
    out[2,2] = c2
    out[2,3] = c3 
    
    out[3,0] = d0
    out[3,1] = d1
    out[3,2] = d2
    out[3,3] = d3 

@njit([(NCDTYPE[:],NFDTYPE[:],NCDTYPE[:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)    
def _rotate_field_rows(a,r,out):
    a0 = a[0]*r[0]-a[2]*r[1]
    a1 = a[1]*r[0]+a[3]*r[1]
    a2 = a[0]*r[1]+a[2]*r[0]
    a3 = -a[1]*r[1]+a[3]*r[0] 
 
    out[0] = a0
    out[1] = a1
    out[2] = a2
    out[3] = a3
    
@njit([(NCDTYPE[:],NFDTYPE[:],NCDTYPE[:])], cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)    
def _rotate_beam_rows(a,r,out):
    a0 = a[0]*r[0]-a[2]*r[1]
    a1 = a[1]*r[0]-a[3]*r[1]
    a2 = a[0]*r[1]+a[2]*r[0]
    a3 = a[1]*r[1]+a[3]*r[0] 
 
    out[0] = a0
    out[1] = a1
    out[2] = a2
    out[3] = a3

@nb.guvectorize([(NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])], "(m),(n,n)->(n,n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotate_field_columns(rv,field,out):
    assert len(rv) >= 2
    assert len(field) == 4
    _rotate_field_columns(rv,field,out)

@nb.guvectorize([(NCDTYPE[:],NFDTYPE[:],NCDTYPE[:])], "(n),(m)->(n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotate_field_rows(field,rv,out):
    assert len(field) == 4
    _rotate_field_rows(field,rv, out)
    

@nb.guvectorize([(NCDTYPE[:],NFDTYPE[:],NCDTYPE[:])], "(n),(m)->(n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotate_beam_rows(field,rv,out):
    assert len(field) == 4
    _rotate_beam_rows(field,rv, out)
    

@nb.guvectorize([(NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])], "(m),(n,n)->(n,n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotate_field_matrix(rv,field,out):
    """
    Performs: 
    
    >>> field = np.random.randn(4,4)*1j
    >>> r = field_rotation_matrix(0.2)
    >>> out = r@field@r.T
    >>> np.allclose(out,rotate_field_matrix(rotation_vector2(0.2), field))
    True
    
    """
    assert len(rv) >= 2
    assert len(field) == 4
    _rotate_field_columns(rv,field,out)
    for i in range(4):
        _rotate_field_rows(field[i],rv,out[i])
        
@nb.guvectorize([(NFDTYPE[:],NCDTYPE[:,:],NCDTYPE[:,:])], "(m),(n,n)->(n,n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotate_beam_matrix(rv,field,out):
    """
    Performs: 
    
    >>> field = np.random.randn(4,4)*1j
    >>> r1 = field_rotation_matrix(0.2)
    >>> r2 = beam_rotation_matrix(0.2)
    >>> out = r1@field@r2.T
    >>> np.allclose(out,rotate_beam_matrix(rotation_vector2(0.2), field))
    True
    
    """
    assert len(rv) >= 2
    assert len(field) == 4
    _rotate_field_columns(rv,field,out)
    for i in range(4):
        _rotate_beam_rows(field[i],rv,out[i])
           
@jit([(NF32DTYPE,NF32DTYPE,NF32DTYPE,NF32DTYPE[:,:]),
      (NF64DTYPE,NF64DTYPE,NF64DTYPE,NFDTYPE[:,:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH) 
def _rotation_matrix(psi,theta,phi, R):
    """Fills rotation matrix values R = Rphi.Rtheta.Rpsi, where rphi and Rpsi are 
    rotations around y and Rtheta around z axis. 
    """
    cospsi = cos(psi)
    sinpsi = sin(psi)
    costheta = cos(theta)
    sintheta = sin(theta)
    cosphi = cos(phi)
    sinphi = sin(phi)

    sinphi_sinpsi = sinphi * sinpsi
    sinphi_cospsi = sinphi * cospsi    

    cosphi_sinpsi = cosphi * sinpsi
    cosphi_cospsi = cosphi * cospsi
    
    R[0,0] = costheta * cosphi_cospsi - sinphi_sinpsi
    R[0,1] = - costheta * cosphi_sinpsi - sinphi_cospsi
    R[0,2] = cosphi * sintheta
    R[1,0] = costheta * sinphi_cospsi + cosphi_sinpsi
    R[1,1] = cosphi_cospsi - costheta * sinphi_sinpsi
    R[1,2] = sintheta * sinphi
    R[2,0] = - cospsi * sintheta
    R[2,1] = sintheta*sinpsi
    R[2,2] = costheta
    

@jit([(NF32DTYPE[:,:],NF32DTYPE[:]),
      (NF64DTYPE[:,:],NFDTYPE[:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)     
def _rotation_angles(R, out):
    """Computes the three Euler angles from the rotation matrix"""
    r22 = max(-1,min(1,R[2,2])) #round rotation matrix in case we have rounding issues in input matrix
    theta = np.arccos(r22)
    #if sin(theta) == 0., then R[1,2] and R[0,2] are zero
    if R[1,2] == 0. and R[0,2] == 0. or theta == 0.:
        #it does not matter what psi is, so set to zero
        psi = 0.
        r11 = max(-1,min(1,R[1,1])) #round rotation matrix in case we have rounding issues in input matrix
        
        #np.arccos(R[1,1]) is phi -psi, but since we set psi ti zero we may set this to phi.
        phi = np.arccos(r11)
    else:
        phi = np.arctan2(R[1,2],R[0,2])
        psi = np.arctan2(R[2,1],-R[2,0])
    out[0] = psi
    out[1] = theta
    out[2] = phi
    
    
@jit([(NF32DTYPE,NF32DTYPE,NF32DTYPE[:,:]),
      (NF64DTYPE,NF64DTYPE,NFDTYPE[:,:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH) 
def _rotation_matrix_uniaxial(theta,phi, R):
    """Fills rotation matrix values R = Rphi.Rtheta, where phi is
    rotations around y and Rtheta around z axis. 
    """
    costheta = cos(theta)
    sintheta = sin(theta)
    cosphi = cos(phi)
    sinphi = sin(phi)
 
    R[0,0] = costheta * cosphi
    R[0,1] =  - sinphi 
    R[0,2] = cosphi * sintheta
    R[1,0] = costheta * sinphi  
    R[1,1] = cosphi
    R[1,2] = sintheta * sinphi
    R[2,0] = -sintheta
    R[2,1] = 0.
    R[2,2] = costheta
    

@nb.guvectorize([(NF32DTYPE[:],NF32DTYPE[:,:]),
                 (NF64DTYPE[:],NFDTYPE[:,:])], "(n)->(n,n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotation_matrix(angles, out):
    """rotation_matrix(angles, out)
    
    Calculates a general rotation matrix for rotations z-y-z psi, theta, phi.
    If out is specified.. it should be 3x3 float matrix.
    
    Parameters
    ----------
    angles : array_like
        A length 3 vector of the three angles
        
    Examples
    --------
    
    >>> a = rotation_matrix([0.12,0.245,0.78])
    
    The same can be obtained by:
        
    >>> Ry = rotation_matrix_z(0.12)
    >>> Rt = rotation_matrix_y(0.245)
    >>> Rf = rotation_matrix_z(0.78)
      
    >>> b = np.dot(Rf,np.dot(Rt,Ry))
    >>> np.allclose(a,b)
    True
    """   
    if len(angles) != 3:
        raise ValueError("Invalid input data shape")
    _rotation_matrix(angles[0],angles[1],angles[2], out)


@nb.guvectorize([(NF32DTYPE[:,:],NF32DTYPE[:]),
                 (NF64DTYPE[:,:],NFDTYPE[:])], "(n,n)->(n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def rotation_angles(matrix, out):
    """Computes Euler rotation angles from rotation matrix.
    
    Numpy broadcasting rules apply.
    
    Parameters
    ----------
    matrix : (..., 3,3) array
        Rotation matrix
    out : ndarray, optional
        Output array
    
    Returns
    -------
    angles : (...,3) ndarray
        Euler angles : psi (z rotation), theta (x rotation), phi (z rotation). 
    """
    
    if len(matrix) != 3:
        raise ValueError("Invalid input data shape")
    _rotation_angles(matrix, out)
    

def rotate_tensor(R,tensor,out = None):
    """Rotates a  tensor, based on the rotation matrix provided
    
    >>> R = rotation_matrix((0.12,0.245,0.78))
    >>> diag = np.array([1.3,1.4,1.5], dtype = CDTYPE)
    >>> tensor = rotate__tensor(R, diag)
    >>> matrix = dtmm2.data.tensor2matrix(tensor)
    
    The same can be obtained by:

    >>> Ry = rotation_matrix_z(0.12)
    >>> Rt = rotation_matrix_y(0.245)
    >>> Rf = rotation_matrix_z(0.78)   
    >>> R = np.dot(Rf,np.dot(Rt,Ry)) 
    
    >>> diag = np.diag([1.3,1.4,1.5]) + 0j
    >>> matrix2 = np.dot(R,np.dot(diag, R.transpose()))
    
    >>> np.allclose(matrix2,matrix)
    True
    """
    tensor = np.asarray(tensor)
    _dummy = _dummy_array36 if tensor.shape[-1] == 3 else _dummy_array66
    return _rotate_tensor_vec(R,tensor,_dummy,out)


@jit([NCDTYPE[:](NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _rotate_tensor(R,tensor,out):
    """Calculates out = R.diagonal.RT of a diagonal tensor"""
    r11 = R[0,0]
    r12 = R[0,1]
    r13 = R[0,2]
    r21 = R[1,0]
    r22 = R[1,1]
    r23 = R[1,2]
    r31 = R[2,0]
    r32 = R[2,1]
    r33 = R[2,2]
    t1 = tensor[0]
    t2 = tensor[1]
    t3 = tensor[2]
    
    t4 = tensor[3]
    t5 = tensor[4]
    t6 = tensor[5]    
    
    a1 = (r11 * t1 + r12 * t4 + r13 * t5)
    a2 = (r13 * t3 + r11 * t5 + r12 * t6)
    a3 = (r12 * t2 + r11 * t4 + r13 * t6)
    
    out[0] = r11 * a1 + r13 * a2 + r12 * a3 
    out[3] = r21 * a1 + r23 * a2 + r22 * a3  
    out[4] = r31 * a1 + r33 * a2 + r32 * a3 
    
    a1 = r21 * t1 + r22 * t4 + r23 * t5 
    a2 = r23 * t3 + r21 * t5 + r22 * t6  
    a3 = r22 * t2 + r21 * t4 + r23 * t6
    
    out[1] =  r21 * a1 + r23 * a2 + r22 * a3
    out[5] =  r31 * a1 + r33 * a2 + r32 * a3
    
    out[2] = r31 * (r31 * t1 + r32 * t4 + r33 * t5) + r33 * (r33 * t3 + r31 * t5 + r32 * t6) + r32 * (r32 * t2 + r31 * t4 + r33 * t6)
    return out

@jit([NCDTYPE[:](NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _rotate_diagonal_tensor(R,tensor,out):
    """Calculates out = R.diagonal.RT of a diagonal tensor"""
    r11 = R[0,0]
    r12 = R[0,1]
    r13 = R[0,2]
    r21 = R[1,0]
    r22 = R[1,1]
    r23 = R[1,2]
    r31 = R[2,0]
    r32 = R[2,1]
    r33 = R[2,2]
    t1 = tensor[0]
    t2 = tensor[1]
    t3 = tensor[2]
      
    a1 = r11 * t1 
    a2 = r13 * t3 
    a3 = r12 * t2 
    
    out[0] = r11 * a1 + r13 * a2 + r12 * a3 
    out[3] = r21 * a1 + r23 * a2 + r22 * a3  
    out[4] = r31 * a1 + r33 * a2 + r32 * a3 
    
    a1 = r21 * t1 
    a2 = r23 * t3 
    a3 = r22 * t2
    
    out[1] =  r21 * a1 + r23 * a2 + r22 * a3
    out[5] =  r31 * a1 + r33 * a2 + r32 * a3
    
    out[2] =  r31 * (r31 * t1 ) + r33 * (r33 * t3 ) + r32 * (r32 * t2 )
    return out


@jit([(NFDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _rotate_matrix(R,m,out):
    """Calculates out = R.matrix.RT of a diagonal tensor"""
    r11 = R[0,0]
    r12 = R[0,1]
    r13 = R[0,2]
    r21 = R[1,0]
    r22 = R[1,1]
    r23 = R[1,2]
    r31 = R[2,0]
    r32 = R[2,1]
    r33 = R[2,2]

    m11 = m[0,0]
    m12 = m[0,1]
    m13 = m[0,2]
    m21 = m[1,0]
    m22 = m[1,1]
    m23 = m[1,2]
    m31 = m[2,0]
    m32 = m[2,1]
    m33 = m[2,2]
    
    a11 = (r11 * m11 + r12 * m21 + r13 * m31)
    a12 = (r11 * m12 + r12 * m22 + r13 * m32)
    a13 = (r11 * m13 + r12 * m23 + r13 * m33)
    
    a21 = (r21 * m11 + r22 * m21 + r23 * m31)
    a22 = (r21 * m12 + r22 * m22 + r23 * m32)
    a23 = (r21 * m13 + r22 * m23 + r23 * m33)
    
    a31 = (r31 * m11 + r32 * m21 + r33 * m31)
    a32 = (r31 * m12 + r32 * m22 + r33 * m32)
    a33 = (r31 * m13 + r32 * m23 + r33 * m33)
    
    out[0,0] = a11 * r11 + a12 * r12 + a13 * r13
    out[0,1] = a11 * r21 + a12 * r22 + a13 * r23
    out[0,2] = a11 * r31 + a12 * r32 + a13 * r33
    
    out[1,0] = a21 * r11 + a22 * r12 + a23 * r13
    out[1,1] = a21 * r21 + a22 * r22 + a23 * r23
    out[1,2] = a21 * r31 + a22 * r32 + a23 * r33
    
    out[2,0] = a31 * r11 + a32 * r12 + a33 * r13
    out[2,1] = a31 * r21 + a32 * r22 + a33 * r23
    out[2,2] = a31 * r31 + a32 * r32 + a33 * r33
     

@nb.guvectorize([(NFDTYPE[:,:],NCDTYPE[:],NCDTYPE[:,:],NCDTYPE[:])], "(m,m),(k),(k,n)->(n)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)
def _rotate_tensor_vec(R,tensor,dummy,out):
    """Calculates out = R.tensor.R.T of a tensor"
    
    >>> R = rotation_matrix((0.12,0.245,0.78))
    >>> tensor = np.array([1.3,1.4,1.5,0.1,0.2,0.3], dtype = CDTYPE)
    >>> tensor = rotate_tensor(R, tensor)
    >>> matrix = tensor2matrix(tensor)
    """
    if len(tensor) == 3:
        _rotate_diagonal_tensor(R,tensor,out)
    elif len(tensor) == 6:
        _rotate_tensor(R,tensor,out)

#for backward compatibility        
rotate_diagonal_tensor = rotate_tensor
    

@nb.guvectorize([(NFDTYPE[:,:],NCDTYPE[:,:],NCDTYPE[:,:])], "(m,m),(m,m)->(m,m)", 
                 target = NUMBA_TARGET, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH)    
def rotate_matrix(R, matrix, out = None):
    """Calculates out = R.matrix.R.T of a 3x3 matrix"
    """
    assert len(matrix) == 3
    _rotate_matrix(R,matrix,out)

@jit([(NF32DTYPE[:, :], NF32DTYPE[:], NF32DTYPE[:]),
      (NF64DTYPE[:, :], NF64DTYPE[:], NFDTYPE[:]),
      (NF32DTYPE[:, :], NC64DTYPE[:], NC64DTYPE[:]),
      (NF64DTYPE[:, :], NC128DTYPE[:], NCDTYPE[:])
      ], nopython=True, cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def _rotate_vector(rotation_matrix, vector, out):

    # Rotate x values
    out0 = vector[0] * rotation_matrix[0, 0] + vector[1] * rotation_matrix[0, 1] + vector[2] * rotation_matrix[0, 2]
    # Rotate y values
    out1 = vector[0] * rotation_matrix[1, 0] + vector[1] * rotation_matrix[1, 1] + vector[2] * rotation_matrix[1, 2]
    # Rotate z values
    out2 = vector[0] * rotation_matrix[2, 0] + vector[1] * rotation_matrix[2, 1] + vector[2] * rotation_matrix[2, 2]

    # Set outputs, return by reference
    out[0] = out0
    out[1] = out1
    out[2] = out2


@nb.guvectorize([(NF32DTYPE[:, :], NF32DTYPE[:], NF32DTYPE[:]),
                 (NF64DTYPE[:, :], NF64DTYPE[:], NFDTYPE[:]), 
                 (NF32DTYPE[:, :], NC64DTYPE[:], NC64DTYPE[:]),
                 (NF64DTYPE[:, :], NC128DTYPE[:], NCDTYPE[:]),                  
                 ], "(n,n),(n)->(n)", cache=NUMBA_CACHE,
                fastmath=NUMBA_FASTMATH, target=NUMBA_TARGET)
def rotate_vector(rotation_matrix, vector, out):
    """
    Rotates vector <vector> using rotation matrix <rotation_matrix>
    rotate_vector(R, vector)

    Calculates out = R.vector of a vector.

    Parameters
    ----------
    rotation_matrix : array
        3x3 rotation matrix
    vector : array
        Input 3-vector to rotate
    out : array, optional
        Output rotated 3-vector

    Returns
    -------
    vector : ndarray
        Rotated vector.
    """
    vector = np.asarray(vector)
    # Ensure size is correct size
    if len(vector) != 3:
        raise ValueError("Invalid input data shape")

    # Perform rotation
    _rotate_vector(rotation_matrix, vector, out)

@nb.guvectorize([(NF32DTYPE[:, :], NC64DTYPE[:], NC64DTYPE[:]),
                 (NF64DTYPE[:, :], NF64DTYPE[:], NFDTYPE[:]), ], "(n,n),(n)->(n)", cache=NUMBA_CACHE,
                fastmath=NUMBA_FASTMATH, target=NUMBA_TARGET)
def rotate_complex_vector(rotation_matrix, vector, out):
    """
    Rotates vector <vector> using rotation matrix <rotation_matrix>
    rotate_vector(R, vector)

    Calculates out = R.vector of a vector.

    Parameters
    ----------
    rotation_matrix : array
        3x3 rotation matrix
    vector : array
        Input 3-vector to rotate
    out : array, optional
        Output rotated 3-vector

    Returns
    -------
    vector : ndarray
        Rotated vector.
    """
    vector = np.asarray(vector)
    # Ensure size is correct size
    if len(vector) != 3:
        raise ValueError("Invalid input data shape")

    # Perform rotation
    _rotate_vector(rotation_matrix, vector, out)
    

@jit([NFDTYPE[:,:](NFDTYPE,NFDTYPE[:],NFDTYPE[:,:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH) 
def _calc_rotations_uniaxial(phi0,element,R):
    theta = element[1]
    phi = element[2] -phi0
    _rotation_matrix_uniaxial(theta,phi, R)
    return R    


@jit([NFDTYPE[:,:](NFDTYPE,NFDTYPE[:],NFDTYPE[:,:])],nopython = True, cache = NUMBA_CACHE, fastmath = NUMBA_FASTMATH) 
def _calc_rotations(phi0,element,R):
    psi = element[0]
    theta = element[1]
    phi = element[2] -phi0
    _rotation_matrix(psi,theta,phi, R)
    return R   

    
if __name__ == "__main__":
    import doctest
    doctest.testmod()