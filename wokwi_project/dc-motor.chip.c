#include "wokwi-api.h"

void chip_init(void) {
  pin_init("M+", INPUT);
  pin_init("M-", INPUT);
}
