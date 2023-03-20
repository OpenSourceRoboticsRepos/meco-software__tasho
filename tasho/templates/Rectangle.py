""" A rectangle in space. """

class Rectangle:

    def __init__(self, frame, ly, lz):
        """
        :param frame: Locates the pose of the rectangle in space.
        The z-axis is assumed to be perpendicular to the rectangle face.
        :type frame: SE(3) expression..

        :param ly: half length-of the rectangle in the y direction.
        :type ly: Double, DM, SX, MX.

        :param lz: half length of the rectangle in the x direction.
        :type ly: Double, DM, SX, MX
        """

        self.frame = frame 
        self.ly = ly
        self.lz = lz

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

