import serial
import time

PORT = "/dev/cu.wchusbserial2130"
BAUD_RATE = 9600

try:
    robot = serial.Serial(
        port=PORT,
        baudrate=BAUD_RATE,
        timeout=1
    )

    time.sleep(2)

    print("Serial port opened successfully!")
    print("Port:", robot.port)
    print("Baud rate:", robot.baudrate)
    print("Connection open:", robot.is_open)

    robot.close()
    print("Connection closed successfully.")

except serial.SerialException as e:
    print("Connection failed:", e)