import pinocchio as pin
from pinocchio import casadi as cpin
import casadi as cs
import numpy as np


# urdf_filename = "./models/robots/Kinova/Gen3/kortex_description/urdf/JACO3_URDF_V11.urdf"
urdf_filename = "/home/alejandro/phd_software/Code/Git_repos/FM_symposium/tasho-fmdemo/front-end/src/assets/urdf/ur10/urdf/ur10.urdf"
# urdf_filename = "./models/robots/ABB/yumi/yumi.urdf"
model    = pin.buildModelFromUrdf(urdf_filename)
# model = pin.buildSampleModelHumanoidRandom()
print('model name: ' + model.name)

data = model.createData()

cmodel = cpin.Model(model)
cdata = cmodel.createData()

qmax = np.full((model.nq,1),np.pi)
q = pin.randomConfiguration(model,-qmax,qmax)
v = np.random.rand(model.nv)
a = np.random.rand(model.nv)
tau = np.random.rand(model.nv)

cq = cs.SX.sym("q",cmodel.nq,1)
cv = cs.SX.sym("v",cmodel.nv,1)
ca = cs.SX.sym("a",cmodel.nv,1)
ctau = cs.SX.sym("tau",cmodel.nv,1)

#########################################################
# Forward and inverse dynamics
#########################################################
f_rnea = cs.Function("rnea",[cq,cv,ca],[cpin.rnea(cmodel,cdata,cq,cv,ca)],["q","v","a"],["tau"])
print(f_rnea)

tau_ref = pin.rnea(model,data,q,v,a)
tau_dm = f_rnea(q,v,a)
assert max(np.array(cs.fabs(tau_dm - tau_ref))) <= 1e-12, "Error with rnea computation"

f_aba = cs.Function("aba",[cq,cv,ctau],[cpin.aba(cmodel,cdata,cq,cv,ctau)],["q","v","tau"],["a"])
print(f_aba)

a_ref = pin.aba(model,data,q,v,tau)
a_dm = f_aba(q,v,tau)
assert max(np.array(cs.fabs(a_dm - a_ref))) <= 1e-12, "Error with aba computation"

#########################################################
# Derivatives
#########################################################
[ddq_dq, ddq_dv, ddq_dtau] = pin.computeABADerivatives(model,data,q,v,tau)

Minv_symm = np.tril(ddq_dtau) + np.triu(ddq_dtau.T, 1)
np.testing.assert_array_equal(data.Minv, Minv_symm, err_msg='Error with Minv')


[ddq_dq_sx, ddq_dv_sx, ddq_dtau_sx] = cpin.computeABADerivatives(cmodel,cdata,cq,cv,ctau)
# ddq_dq_sx = cdata.ddq_dq
# ddq_dv_sx = cdata.ddq_dv
# ddq_dtau_sx = cdata.Minv

f_J_aba = cs.Function("J_aba",[cq,cv,ctau],[cs.horzcat(ddq_dq_sx, ddq_dv_sx, ddq_dtau_sx)],["q","v","tau"],["J_aba"])
print(f_J_aba)

np.testing.assert_array_almost_equal(f_J_aba(q,v,tau), np.concatenate((data.ddq_dq, data.ddq_dv, data.Minv), axis=1), decimal=10, err_msg='Error with J_aba')


[dtau_dq, dtau_dv, dtau_da] = pin.computeRNEADerivatives(model,data,q,v,a)

M_symm = np.tril(dtau_da) + np.triu(dtau_da.T, 1)
np.testing.assert_array_equal(data.M, M_symm, err_msg='Error with M')

[dtau_dq_sx, dtau_dv_sx, dtau_da_sx] =  cpin.computeRNEADerivatives(cmodel,cdata,cq,cv,ca)

f_J_rnea = cs.Function("J_rnea",[cq,cv,ca],[cs.horzcat(dtau_dq_sx, dtau_dv_sx, dtau_da_sx)],["q","v","a"],["J_rnea"])
print(f_J_rnea)

np.testing.assert_array_almost_equal(f_J_rnea(q,v,a), np.concatenate((data.dtau_dq, data.dtau_dv, data.M), axis=1), decimal=10, err_msg='Error with J_rnea')

#########################################################
# Forward kinematics
#########################################################

cpin.forwardKinematics(cmodel,cdata,cq)
cpin.updateFramePlacements(cmodel,cdata)

frame_idx = cmodel.getFrameId('ee_link')

# pos_sx = cdata.oMf[frame_idx].translation()
pos_sx = cdata.oMf[frame_idx].translation

pos_ee = cs.Function("pos_ee",[cq],[pos_sx],["q"],["pos_ee"])
# pos_ee.save('ur10_ee_fk.casadi')
print(pos_ee)
print("pos_ee = ", pos_ee([0, -1.0472, 1.0472, -1.5708, -1.5708, 0]))

# print(f_aba(cq, cv, ctau))

# f_J_rnea.save('f_J_rnea.casadi')



# [dtau_dq_sx, dtau_dv_sx, dtau_da_sx] =  cpin.computeRNEADerivatives(cmodel,cdata,cq,cv,ca)
