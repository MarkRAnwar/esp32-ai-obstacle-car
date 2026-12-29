#include "wokwi-api.h"

void chip_init(void) {
  pin_init("IN+", INPUT);
  pin_init("IN-", INPUT);
  pin_init("OUT-", INPUT);
  pin_init("OUT+", OUTPUT_HIGH);
}
