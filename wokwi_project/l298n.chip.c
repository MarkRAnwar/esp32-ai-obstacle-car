#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  pin_t ena, in1, in2, in3, in4, enb;
  pin_t out1, out2, out3, out4;
  int last_state;
} chip_state_t;

static void update_motors(chip_state_t *chip) {
  int i1 = pin_read(chip->in1);
  int i2 = pin_read(chip->in2);
  int i3 = pin_read(chip->in3);
  int i4 = pin_read(chip->in4);

  pin_write(chip->out1, i1 ? HIGH : LOW);
  pin_write(chip->out2, i2 ? HIGH : LOW);
  pin_write(chip->out3, i3 ? HIGH : LOW);
  pin_write(chip->out4, i4 ? HIGH : LOW);

  int state = (i1 << 3) | (i2 << 2) | (i3 << 1) | i4;
  if (state != chip->last_state) {
    chip->last_state = state;
    if (i1 && !i2 && i3 && !i4) {
      printf("[L298N] 4WD FORWARD\n");
    } else if (!i1 && i2 && !i3 && i4) {
      printf("[L298N] 4WD REVERSE\n");
    } else if (!i1 && i2 && i3 && !i4) {
      printf("[L298N] 4WD SKID-TURN LEFT\n");
    } else if (i1 && !i2 && !i3 && i4) {
      printf("[L298N] 4WD SKID-TURN RIGHT\n");
    } else if (!i1 && !i2 && !i3 && !i4) {
      printf("[L298N] 4WD STOPPED\n");
    }
  }
}

static void on_pin_change(void *user_data, pin_t pin, uint32_t value) {
  (void)pin;
  (void)value;
  update_motors((chip_state_t *)user_data);
}

void chip_init(void) {
  chip_state_t *chip = malloc(sizeof(chip_state_t));
  chip->last_state = -1;

  chip->ena = pin_init("ENA", INPUT);
  chip->in1 = pin_init("IN1", INPUT);
  chip->in2 = pin_init("IN2", INPUT);
  chip->in3 = pin_init("IN3", INPUT);
  chip->in4 = pin_init("IN4", INPUT);
  chip->enb = pin_init("ENB", INPUT);

  chip->out1 = pin_init("OUT1", OUTPUT);
  chip->out2 = pin_init("OUT2", OUTPUT);
  chip->out3 = pin_init("OUT3", OUTPUT);
  chip->out4 = pin_init("OUT4", OUTPUT);

  pin_init("12V", INPUT);
  pin_init("5V_NC", INPUT);
  pin_init("GND_M", INPUT);
  pin_init("GND", INPUT);

  const pin_watch_config_t watch_cfg = {
    .edge = BOTH,
    .pin_change = on_pin_change,
    .user_data = chip
  };
  pin_watch(chip->in1, &watch_cfg);
  pin_watch(chip->in2, &watch_cfg);
  pin_watch(chip->in3, &watch_cfg);
  pin_watch(chip->in4, &watch_cfg);

  update_motors(chip);
}
