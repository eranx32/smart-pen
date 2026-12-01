#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <math.h>
#include "tiny_pen_engine.h"
#include "tiny_pen_rasterizer.h"
#include "tiny_pen_weights_en.h"
#include "tiny_pen_weights_he.h"

OnChipStrokeCapture stroke_capture;
PenCharsetMode current_charset = PEN_MODE_HEB;  // Switch live via Serial: 'E', 'N', or 'H'


// ============================================================
// Pin Definitions (ESP32-C3 Custom PCB)
// ============================================================
constexpr int PIN_I2C_SDA    = 4;   // IO4  -> BNO055 SDA
constexpr int PIN_I2C_SCL    = 5;   // IO5  -> BNO055 SCL

constexpr int PIN_SPI_MOSI   = 0;   // IO0  -> PMW3901 MOSI
constexpr int PIN_SPI_MISO   = 1;   // IO1  -> PMW3901 MISO
constexpr int PIN_SPI_SCLK   = 10;  // IO10 -> PMW3901 SCLK
constexpr int PIN_PMW_CS     = 7;   // IO7  -> PMW3901 NCS
constexpr int PIN_PMW_NRESET = 2;   // IO2  -> PMW3901 NRESET

constexpr int PEN_BTN_PIN    = 6;   // IO6  -> DRAW button (Active LOW)

// ============================================================
// 3D Rigid Camera-to-IMU Calibration (Multi-Pose Fitted Model)
// Orthonormal PMW3901 camera basis expressed in BNO055 Body frame
// ============================================================
struct Vec3 { float x, y, z; };
struct Quat { float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f; };
struct FlowSample { int16_t dx = 0, dy = 0; uint8_t squal = 0, motion = 0; bool valid = false; };

constexpr Vec3 CAM_X_B = { +0.16668f, +0.98234f, +0.08501f };
constexpr Vec3 CAM_Y_B = { +0.19202f, -0.11690f, +0.97440f };
constexpr Vec3 CAM_Z_B = { -0.96713f, +0.14609f, +0.20812f }; // Optical axis toward desk

// Sensor-height model: h(q) = H0 + dot(R_TIP_B, up_B)
constexpr Vec3  R_TIP_B = { +0.25979f, -0.07359f, -0.08564f };
constexpr float H0      = 0.19964f;

// Desk orientation offset in BNO055 World XY plane
constexpr float DESK_YAW_OFFSET_DEG = -2.28f;

// Output scale & optical quality guards
constexpr float   DRAW_SCALE  = 0.005f;
constexpr uint8_t MIN_SQUAL   = 25;     // Reject frames with weak optical lock
constexpr float   MIN_COS_ALT = 0.25f;  // Guard against extreme horizontal tilt

// ============================================================
// BNO055 HID-over-I2C Driver (Quaternion Mode)
// ============================================================
class BNO055Hid {
public:
  static constexpr uint8_t  I2C_ADDR       = 0x40;
  static constexpr uint16_t HID_CMD_REG    = 0x0005;
  static constexpr uint16_t HID_DATA_REG   = 0x0006;
  static constexpr uint8_t  REPORT_ID_QUAT = 5;

  bool begin(int sdaPin, int sclPin, uint16_t intervalMs = 10) {
    Wire.begin(sdaPin, sclPin, 100000);
    Wire.setTimeOut(50);

    Wire.beginTransmission(I2C_ADDR);
    if (Wire.endTransmission() != 0) return false;

    sendHidCommand(0x08, 0x00); // SET_POWER ON
    delay(50);
    sendHidCommand(0x01, 0x00); // RESET
    delay(250);
    Wire.requestFrom((uint8_t)I2C_ADDR, (uint8_t)2);
    while (Wire.available()) Wire.read();

    bool okQ = enableSensor(REPORT_ID_QUAT, intervalMs);
    delay(150);
    return okQ;
  }

  bool readQuaternion(Quat& q) {
    uint8_t buf[16];
    if (getHidReport(1, REPORT_ID_QUAT, buf, 13) < 13) return false;
    if (buf[2] != REPORT_ID_QUAT) return false;

    q.x = readLE16Signed(buf, 5)  * 0.001f;
    q.y = readLE16Signed(buf, 7)  * 0.001f;
    q.z = readLE16Signed(buf, 9)  * 0.001f;
    q.w = readLE16Signed(buf, 11) * 0.001f;

    float norm = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (norm > 0.001f) {
      q.x /= norm; q.y /= norm; q.z /= norm; q.w /= norm;
    }
    return true;
  }

private:
  static int16_t readLE16Signed(const uint8_t* b, int o) {
    return (int16_t)((uint16_t)b[o] | ((uint16_t)b[o + 1] << 8));
  }
  static uint16_t readLE16Unsigned(const uint8_t* b, int o) {
    return (uint16_t)b[o] | ((uint16_t)b[o + 1] << 8);
  }

  void sendHidCommand(uint8_t opCode, uint8_t lowByte) {
    Wire.beginTransmission(I2C_ADDR);
    Wire.write(HID_CMD_REG & 0xFF); Wire.write(HID_CMD_REG >> 8);
    Wire.write(lowByte); Wire.write(opCode);
    Wire.endTransmission(true);
  }

  int getHidReport(uint8_t type, uint8_t id, uint8_t* out, uint8_t maxLen) {
    Wire.beginTransmission(I2C_ADDR);
    Wire.write(HID_CMD_REG & 0xFF); Wire.write(HID_CMD_REG >> 8);
    Wire.write(((type & 0x03) << 4) | (id & 0x0F));
    Wire.write(0x02);
    Wire.write(HID_DATA_REG & 0xFF); Wire.write(HID_DATA_REG >> 8);
    if (Wire.endTransmission(false) != 0) return -1;

    uint8_t n = Wire.requestFrom((uint8_t)I2C_ADDR, maxLen);
    for (uint8_t i = 0; i < n; i++) out[i] = Wire.read();
    if (n < 2) return 0;
    uint16_t len = readLE16Unsigned(out, 0);
    if (len <= 2 || len == 0xFFFF) return 0;
    return (len < n) ? len : n;
  }

  bool setHidFeatureReport(uint8_t id, const uint8_t* pkt, uint8_t len) {
    Wire.beginTransmission(I2C_ADDR);
    Wire.write(HID_CMD_REG & 0xFF); Wire.write(HID_CMD_REG >> 8);
    Wire.write(0x30 | (id & 0x0F));
    Wire.write(0x03);
    Wire.write(HID_DATA_REG & 0xFF); Wire.write(HID_DATA_REG >> 8);
    Wire.write(pkt, len);
    return (Wire.endTransmission(true) == 0);
  }

  bool enableSensor(uint8_t id, uint16_t intervalMs) {
    uint8_t feat[32] = {0};
    int len = getHidReport(3, id, feat, sizeof(feat));
    if (len < 19) return false;
    feat[4] = 0x02;
    feat[5] = 0x02;
    feat[7] = intervalMs & 0xFF;
    feat[8] = (intervalMs >> 8) & 0xFF;
    feat[9] = 0x00;
    feat[10] = 0x00;
    bool ok = setHidFeatureReport(id, feat, (uint8_t)len);
    delay(25);
    return ok;
  }
};

// ============================================================
// PMW3901 Optical Flow SPI Driver
// ============================================================
class PMW3901Flow {
public:
  static constexpr uint32_t SPI_FREQ = 2000000;

  bool begin(int sclk, int miso, int mosi, int cs, int nreset) {
    _cs = cs;
    pinMode(_cs, OUTPUT); digitalWrite(_cs, HIGH);
    pinMode(nreset, OUTPUT);
    digitalWrite(nreset, LOW); delay(10);
    digitalWrite(nreset, HIGH); delay(50);

    SPI.begin(sclk, miso, mosi, _cs);
    digitalWrite(_cs, HIGH); delay(1);
    digitalWrite(_cs, LOW);  delay(1);
    digitalWrite(_cs, HIGH); delay(1);

    writeReg(0x3A, 0x5A); delay(5);
    if (readReg(0x00) != 0x49 || readReg(0x5F) != 0xB6) return false;

    for (uint8_t r = 0x02; r <= 0x06; r++) readReg(r);
    initRegisters();
    return true;
  }

  FlowSample readMotion() {
    FlowSample s;
    s.motion    = readReg(0x02);
    uint8_t dxL = readReg(0x03); uint8_t dxH = readReg(0x04);
    uint8_t dyL = readReg(0x05); uint8_t dyH = readReg(0x06);
    s.squal     = readReg(0x07);
    s.dx = (int16_t)((uint16_t)dxL | ((uint16_t)dxH << 8));
    s.dy = (int16_t)((uint16_t)dyL | ((uint16_t)dyH << 8));
    s.valid = (s.motion & 0x80) != 0;
    return s;
  }

private:
  int _cs = -1;
  struct RegVal { uint8_t reg, val; };

  uint8_t readReg(uint8_t reg) {
    SPI.beginTransaction(SPISettings(SPI_FREQ, MSBFIRST, SPI_MODE3));
    digitalWrite(_cs, LOW); delayMicroseconds(50);
    SPI.transfer(reg & 0x7F); delayMicroseconds(50);
    uint8_t v = SPI.transfer(0x00);
    delayMicroseconds(50); digitalWrite(_cs, HIGH);
    SPI.endTransaction(); delayMicroseconds(50);
    return v;
  }

  void writeReg(uint8_t reg, uint8_t val) {
    SPI.beginTransaction(SPISettings(SPI_FREQ, MSBFIRST, SPI_MODE3));
    digitalWrite(_cs, LOW); delayMicroseconds(50);
    SPI.transfer(reg | 0x80); SPI.transfer(val);
    delayMicroseconds(50); digitalWrite(_cs, HIGH);
    SPI.endTransaction(); delayMicroseconds(50);
  }

  void initRegisters() {
    static const RegVal p1[] = {
      {0x7F,0x00},{0x61,0xAD},{0x7F,0x03},{0x40,0x00},{0x7F,0x05},{0x41,0xB3},
      {0x43,0xF1},{0x45,0x14},{0x5B,0x32},{0x5F,0x34},{0x7B,0x08},{0x7F,0x06},
      {0x44,0x1B},{0x40,0xBF},{0x4E,0x3F},{0x7F,0x08},{0x65,0x20},{0x6A,0x18},
      {0x7F,0x09},{0x4F,0xAF},{0x5F,0x40},{0x48,0x80},{0x49,0x80},{0x57,0x77},
      {0x60,0x78},{0x61,0x78},{0x62,0x08},{0x63,0x50},{0x7F,0x0A},{0x45,0x60},
      {0x7F,0x00},{0x4D,0x11},{0x55,0x80},{0x74,0x21},{0x75,0x1F},{0x4A,0x78},
      {0x4B,0x78},{0x44,0x08},{0x45,0x50},{0x64,0xFF},{0x65,0x1F},{0x7F,0x14},
      {0x65,0x60},{0x66,0x08},{0x63,0x70},{0x7F,0x15},{0x48,0x48},{0x7F,0x07},
      {0x41,0x0D},{0x43,0x14},{0x4B,0x0E},{0x45,0x0F},{0x44,0x42},{0x4C,0x80},
      {0x7F,0x10},{0x5B,0x02},{0x7F,0x07},{0x40,0x41},{0x70,0x00}
    };
    static const RegVal p2[] = {
      {0x32,0x44},{0x7F,0x07},{0x40,0x40},{0x7F,0x06},{0x62,0xF0},{0x63,0x00},
      {0x7F,0x0D},{0x48,0xC0},{0x6F,0xD5},{0x7F,0x00},{0x5B,0xA0},{0x4E,0xA8},
      {0x5A,0x50},{0x40,0x80}
    };
    for (const auto& i : p1) writeReg(i.reg, i.val);
    delay(100);
    for (const auto& i : p2) writeReg(i.reg, i.val);
  }
};

// ============================================================
// 3D Geometry Helpers
// ============================================================
static inline float dot3(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec3 bodyToWorld(const Quat& q, const Vec3& v) {
  float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
  float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
  float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

  return {
    (1.0f - 2.0f * (yy + zz)) * v.x + 2.0f * (xy - wz) * v.y + 2.0f * (xz + wy) * v.z,
    2.0f * (xy + wz) * v.x + (1.0f - 2.0f * (xx + zz)) * v.y + 2.0f * (yz - wx) * v.z,
    2.0f * (xz - wy) * v.x + 2.0f * (yz + wx) * v.y + (1.0f - 2.0f * (xx + yy)) * v.z
  };
}

// ============================================================
// Application State & FreeRTOS Queues
// ============================================================
struct InferJob {
  uint8_t img[28 * 28];
  PenCharsetMode mode;
  float raw_h_px;
};

struct InferResult {
  TinyPenPrediction pred;
  float raw_h_px;
};

BNO055Hid   imu;
PMW3901Flow flow;

Quat  lastQuat;
float pos_x   = 0.0f;
float pos_y   = 0.0f;
float cosDesk = 1.0f;
float sinDesk = 0.0f;

QueueHandle_t inferQueue  = nullptr;
QueueHandle_t resultQueue = nullptr;

// ============================================================
// High-Priority 50Hz Sensor & Telemetry Task (Priority 2)
// Exclusively owns I2C, SPI, Serial, and stroke_capture
// ============================================================
void sensorTask(void* pvParameters) {
  static InferJob txJob;
  InferResult rxRes;

  TickType_t lastWake = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(20); // Strict 50Hz cadence

  for (;;) {
    vTaskDelayUntil(&lastWake, period);

    // 1. Read live orientation quaternion from BNO055
    Quat q;
    if (imu.readQuaternion(q)) {
      lastQuat = q;
    }

    // 2. Read raw optical flow and project onto desk coordinates
    FlowSample fs = flow.readMotion();
    if (fs.valid && fs.squal >= MIN_SQUAL && (fs.dx != 0 || fs.dy != 0)) {
      Vec3 upB = {
        2.0f * (lastQuat.x * lastQuat.z - lastQuat.w * lastQuat.y),
        2.0f * (lastQuat.y * lastQuat.z + lastQuat.w * lastQuat.x),
        1.0f - 2.0f * (lastQuat.x * lastQuat.x + lastQuat.y * lastQuat.y)
      };

      float cosAlpha = -dot3(CAM_Z_B, upB);
      if (cosAlpha >= MIN_COS_ALT) {
        float h = H0 + dot3(R_TIP_B, upB);
        if (h < 0.15f) h = 0.15f;
        float d = h / cosAlpha;

        Vec3 cxW = bodyToWorld(lastQuat, CAM_X_B);
        Vec3 cyW = bodyToWorld(lastQuat, CAM_Y_B);

        float a00 =  cxW.x * cosDesk + cxW.y * sinDesk;
        float a01 = -cxW.x * sinDesk + cxW.y * cosDesk;
        float a10 =  cyW.x * cosDesk + cyW.y * sinDesk;
        float a11 = -cyW.x * sinDesk + cyW.y * cosDesk;

        float det = a00 * a11 - a01 * a10;
        if (fabsf(det) >= MIN_COS_ALT) {
          float scale = (d / det) * DRAW_SCALE;
          float dx = (float)fs.dx;
          float dy = (float)fs.dy;

          pos_x += scale * ( a11 * dx - a01 * dy);
          pos_y += scale * (-a10 * dx + a00 * dy);
        }
      }
    }

    int isPressed = (digitalRead(PEN_BTN_PIN) == LOW) ? 1 : 0;

    // 3. Stream telemetry over Serial to host Python canvas
    Serial.print("PosX:");  Serial.print(pos_x, 4);
    Serial.print(",PosY:"); Serial.print(pos_y, 4);
    Serial.print(",Btn:");  Serial.println(isPressed);

    // 4. Print any finished AI predictions asynchronously without stalling sensors
    while (xQueueReceive(resultQueue, &rxRes, 0) == pdTRUE) {
      Serial.printf("CHAR:%s,CONF:%.1f,MS:%lu,H:%.0f\n",
                    rxRes.pred.label,
                    rxRes.pred.confidence * 100.0f,
                    (unsigned long)rxRes.pred.infer_ms,
                    rxRes.raw_h_px);
    }

    // 5. Handle live mode switch commands from Serial ('E'=ENG, 'N'=NUM, 'H'=HEB)
    while (Serial.available() > 0) {
      char cmd = Serial.read();
      if (cmd == 'E' || cmd == 'e')      { current_charset = PEN_MODE_ENG; Serial.println("MODE:ENG"); }
      else if (cmd == 'N' || cmd == 'n') { current_charset = PEN_MODE_NUM; Serial.println("MODE:NUM"); }
      else if (cmd == 'H' || cmd == 'h') { current_charset = PEN_MODE_HEB; Serial.println("MODE:HEB"); }
    }

    // 6. Capture strokes and offload completed 28x28 character to low-priority AI task
    if (stroke_capture.update(pos_x, pos_y, isPressed, millis(), txJob.img, txJob.raw_h_px)) {
      txJob.mode = current_charset;
      xQueueSend(inferQueue, &txJob, 0); // Non-blocking enqueue
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);

  pinMode(PEN_BTN_PIN, INPUT_PULLUP);

  float psi0Rad = DESK_YAW_OFFSET_DEG * (PI / 180.0f);
  cosDesk = cosf(psi0Rad);
  sinDesk = sinf(psi0Rad);

  if (!flow.begin(PIN_SPI_SCLK, PIN_SPI_MISO, PIN_SPI_MOSI, PIN_PMW_CS, PIN_PMW_NRESET)) {
    Serial.println("Error initializing PMW3901!");
    while (1) delay(1000);
  }

  if (!imu.begin(PIN_I2C_SDA, PIN_I2C_SCL, 10)) {
    Serial.println("Error initializing BNO055!");
    while (1) delay(1000);
  }

  delay(300);
  imu.readQuaternion(lastQuat);

  // Create inter-task queues (3 pending characters = ~2.4 KB RAM)
  inferQueue  = xQueueCreate(3, sizeof(InferJob));
  resultQueue = xQueueCreate(4, sizeof(InferResult));

  // Spawn high-priority 50Hz sensor task (preempts Arduino loopTask at priority 1)
  xTaskCreate(sensorTask, "SensorTask", 4096, nullptr, 2, nullptr);
}

// ============================================================
// Low-Priority Background AI Inference Task (Arduino loopTask, Priority 1)
// ============================================================
void loop() {
  static InferJob rxJob;

  // Block at 0% CPU until sensorTask enqueues a finished character
  if (xQueueReceive(inferQueue, &rxJob, portMAX_DELAY) == pdTRUE) {
    const TinyPenModel& active_model =
        (rxJob.mode == PEN_MODE_HEB) ? TINY_PEN_MODEL_HE : TINY_PEN_MODEL_EN;

    InferResult res;
    res.pred = tiny_pen_predict(active_model, rxJob.img, rxJob.mode, rxJob.raw_h_px);
    res.raw_h_px = rxJob.raw_h_px;

    xQueueSend(resultQueue, &res, 0);
  }
}