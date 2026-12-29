#include "wokwi-api.h"

void chip_init(void) {
  pin_init("BAT+", OUTPUT_HIGH);
  pin_init("BAT-", INPUT);
}
