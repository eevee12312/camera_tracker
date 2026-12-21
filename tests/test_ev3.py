import ev3_dc as ev3
from time import sleep

with ev3.Motor(
    ev3.PORT_B,
    protocol=ev3.BLUETOOTH,
    host="00:16:53:65:77:3D"
) as motor:

    print("Motor connected!")

    print(dir(motor))
    motor.start_move(speed=100)
    sleep(3)

    motor.stop()
    print("motor stopped")