import MotionCommander

def fly_one_side(mcmd, distance):
    mcmd.forward(distance)
    mcmd.turn_left(90)



for _ in range(4):
    fly_one_side(mcmd, 0.4)
