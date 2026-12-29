#include "wokwi-api.h"
#include <stdio.h>

void chip_init(void) {
  pin_init("5V", INPUT);
  pin_init("GND", INPUT);
  printf("[ESP32-CAM] Powered on 5V rail (SoftAP RobotCar_AI 192.168.4.1 ready)\n");
}
