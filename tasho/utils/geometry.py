# library for several simple geometric operations
import casadi as cs
from copy import deepcopy
import numpy as np

def inv_T_matrix(T):

    T_inv = cs.horzcat(
        cs.horzcat(T[0:3, 0:3].T, cs.mtimes(-T[0:3, 0:3].T, T[0:3, 3])).T, [0, 0, 0, 1]
    ).T

    return T_inv

def  quat_to_rot( q ):

    q = q / cs.sqrt(cs.sumsqr(q))

    q0s = q[0]*q[0]
    q1s = q[1]*q[1]
    q2s = q[2]*q[2]
    q3s = q[3]*q[3]
    q01 = q[0]*q[1]
    q02 = q[0]*q[2]
    q03 = q[0]*q[3]
    q12 = q[1]*q[2]
    q13 = q[3]*q[1]
    q23 = q[2]*q[3]

    E = 2 * cs.vertcat(
            cs.horzcat(q0s+q1s-0.5, q12 + q03,   q13 - q02),
    	    cs.horzcat(q12 - q03,   q0s+q2s-0.5, q23 + q01),
    	    cs.horzcat(q13 + q02,   q23 - q01,   q0s+q3s-0.5)
    )

    return E.T

def rot_to_quat(R):
    # https://answers.ros.org/question/388140/converting-a-rotation-matrix-to-quaternions-in-python/
    # Cannot use with casadi symbolic objects
    #q0 = qw
    t = R[0,0] + R[1,1] + R[2,2]
    q = cs.DM(4,1)
    if(t > 0):
        t = cs.sqrt(t + 1)
        q[0] = 0.5 * t
        t = 0.5/t
        q[1] = (R[2,1] - R[1,2]) * t
        q[2] = (R[0,2] - R[2,0]) * t
        q[3] = (R[1,0] - R[0,1]) * t

    else:
        i = 0
        if (R[1,1] > R[0,0]):
            i = 1
        if (R[2,2] > R[i,i]):
            i = 2
        j = (i+1)%3
        k = (j+1)%3

        t = np.sqrt(R[i,i] - R[j,j] - R[k,k] + 1)
        q[i] = 0.5 * t
        t = 0.5 / t
        w = (R[k,j] - R[j,k]) * t
        q[j] = (R[j,i] + R[i,j]) * t
        q[k] = (R[k,i] + R[i,k]) * t

        q = cs.vcat([w, q[0:3]])

    return q

def pose_from_rot_trans(rot, trans):

    P = cs.vertcat(cs.horzcat(rot, trans),
                    cs.hcat([0, 0, 0, 1]))
    
    return P


def cross_vec2mat(v, format="MX"):

    """Takes in a 3 dimensonal vector and returns a skew symmetric matrix
    cross product matrix"""

    if format == "MX":
        R = cs.MX(3, 3)

    elif format == "SX":
        R = cs.SX(3, 3)

    elif format == "DM":
        R = cs.DM(3, 3)

    R[0, 1] = -v[2]
    R[0, 2] = v[1]
    R[1, 0] = v[2]
    R[1, 2] = -v[0]
    R[2, 0] = -v[1]
    R[2, 1] = v[0]

    return R


def cross_mat2vec(W, format="MX"):

    """ Takes in a skew-symmetric cross product matrix and returns a vector"""

    v = cs.vertcat(W[2, 1],
        W[0, 2],
        W[1, 0])

    return v


def cross_prod(x, y, format="MX"):

    """ Takes in two vectors and returns their cross product"""

    v = cs.vertcat(x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0])

    return v

def rotmat_to_axistimesangle(R, reg = 1e-6):

    unnormalized_axis = cs.vertcat(
        (R[2, 1] - R[1, 2]), (R[0, 2] - R[2, 0]), (R[1, 0] - R[0, 1])
    )

    return unnormalized_axis

def rotmat_to_axisangle(R, reg = 1e-6):

    cos_theta = (R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2
    unnormalized_axis = cs.vertcat(
        (R[2, 1] - R[1, 2]), (R[0, 2] - R[2, 0]), (R[1, 0] - R[0, 1])
    )
    sin_theta = (cs.sqrt(cs.sumsqr(unnormalized_axis)+reg) - reg**0.5) / 2
    # Adding by a small number to avoid singularity

    theta = cs.atan2(sin_theta, cos_theta)
    axis = unnormalized_axis
    axis = unnormalized_axis / cs.sqrt(cs.sumsqr(unnormalized_axis) + reg*1e-16)

    return theta, axis

def rotmat_to_axisangle2(R, reg = 1e-6):

    theta, axis = rotmat_to_axisangle(R, reg)

    return cs.vertcat(theta, axis)

def rotate_z(theta):

    R = type(theta).eye(3)
    R[1:3, 1:3] = cs.vertcat(
                    cs.horzcat(cs.cos(theta), -cs.sin(theta)),
                    cs.horzcat(cs.sin(theta), cs.cos(theta)) )

    return R

def get_random_quat():

    random_quat = np.random.random((4,1))
    random_quat /= np.sqrt(random_quat.T.dot(random_quat))

    return random_quat

def get_random_rotmat():

    return quat_to_rot(get_random_quat())


def get_random_pose():


    rot_mat = get_random_rotmat()
    random_pos = np.random.random((3,1))

    pos = cs.horzcat(cs.DM(rot_mat), cs.DM(random_pos))
    pos = cs.vertcat(pos, cs.DM([0, 0, 0, 1]).T)

    return pos