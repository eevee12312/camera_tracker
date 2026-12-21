import ev3_dc as ev3
#python3 -m pip install ev3_dc

brick = ev3.EV3(protocol=ev3.USB)

pan = ev3.Motor(ev3.PORT_A, ev3_obj=brick)
tilt = ev3.Motor(ev3.PORT_B, ev3_obj=brick)

pan.move_by(90, speed=20).start()