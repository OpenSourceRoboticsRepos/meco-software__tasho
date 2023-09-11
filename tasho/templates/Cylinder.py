class Cylinder:

    def __init__(self, frame, lz, r):
        """
        :param frame: Locates the cylinder attached frame's pose relative to a global frame. The z-axis of the frame is assumed to point in the direction of cylinder height. 
        :type frame: SE(3) expression.

        :param lz: The half height of the cylinder in meter.
        :type lz: Double, DM, SX, MX.

        :param r: The radius of the cylinder in meter.
        :type r: Floating-type scalar.
        """

        self.frame = frame
        self.lz = lz
        self.r = r