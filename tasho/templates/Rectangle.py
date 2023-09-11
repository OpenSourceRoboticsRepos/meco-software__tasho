""" A rectangle in space. """

class Rectangle:

    def __init__(self, frame, lx, ly):
        """
        :param frame: Locates the pose of the rectangle in space.
        The z-axis is assumed to be perpendicular to the rectangle face.
        :type frame: SE(3) expression..

        :param lx: half length-of the rectangle in the y direction.
        :type lx: Double, DM, SX, MX.

        :param ly: half length of the rectangle in the z direction.
        :type ly: Double, DM, SX, MX
        """

        self.frame = frame 
        self.lx = lx
        self.ly = ly


