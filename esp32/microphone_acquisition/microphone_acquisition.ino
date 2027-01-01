// INMP441 -> ESP32 -> USB serial, 16 kHz mono 16-bit. Compiled with the "esp32" Arduino core 4.0.0.
// Board: classic ESP32 DevKit V1. Other variants (S3, C3) need different pins.
// Wiring: VDD->3V3 (never 5V)  GND->GND  L/R->GND  SCK->26  WS->25  SD->33
// Packet format is defined in live.py; change both together.
#include <driver/i2s_std.h>
#include <esp_rom_crc.h>

const gpio_num_t PIN_SCK = GPIO_NUM_26, PIN_WS = GPIO_NUM_25, PIN_SD = GPIO_NUM_33;
const uint32_t SAMPLE_RATE = 16000, BAUD = 921600;
const int BLOCK = 256;
// Calibrate: 16 is no gain, each step down doubles it. 14 (x4) lifts quiet speech and clips near 108 dB SPL.
const int SHIFT = 14;

struct __attribute__((packed)) Packet {
  char magic[4];
  uint32_t seq;
  int16_t samples[BLOCK];
  uint32_t crc;  // over seq + samples
};

i2s_chan_handle_t rx;
Packet packet = {{'C', 'O', 'U', 'G'}, 0, {0}, 0};
int32_t raw[BLOCK];
volatile uint32_t dropped = 0;

// The driver threw away one DMA buffer (one block) because loop() was too slow.
bool IRAM_ATTR onOverflow(i2s_chan_handle_t, i2s_event_data_t *, void *) {
  dropped = dropped + 1;
  return false;
}

void setup() {
  Serial.setTxBufferSize(4096);
  Serial.begin(BAUD);

  i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chan.dma_desc_num = 8;  // 128 ms of slack
  chan.dma_frame_num = BLOCK;
  ESP_ERROR_CHECK(i2s_new_channel(&chan, NULL, &rx));

  i2s_std_config_t cfg = {
    .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = { .mclk = I2S_GPIO_UNUSED, .bclk = PIN_SCK, .ws = PIN_WS, .dout = I2S_GPIO_UNUSED, .din = PIN_SD },
  };
  cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;  // L/R tied to GND; if all samples are 0, try RIGHT
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &cfg));

  i2s_event_callbacks_t callbacks = {};
  callbacks.on_recv_q_ovf = onOverflow;
  ESP_ERROR_CHECK(i2s_channel_register_event_callback(rx, &callbacks, NULL));
  ESP_ERROR_CHECK(i2s_channel_enable(rx));
}

void loop() {
  static uint32_t sent = 0;
  size_t got = 0;
  if (i2s_channel_read(rx, raw, sizeof(raw), &got, 1000) != ESP_OK || got != sizeof(raw)) return;

  for (int i = 0; i < BLOCK; i++) {
    packet.samples[i] = constrain(raw[i] >> SHIFT, -32768, 32767);  // 24-bit sample sits at the top of 32 bits
  }
  packet.seq = sent++ + dropped;  // dropped blocks leave a gap, which the laptop counts as lost packets
  packet.crc = esp_rom_crc32_le(0, (const uint8_t *)&packet.seq, sizeof(packet.seq) + sizeof(packet.samples));
  Serial.write((const uint8_t *)&packet, sizeof(packet));
}
