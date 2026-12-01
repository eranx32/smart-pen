#ifndef TINY_PEN_BLE_H_
#define TINY_PEN_BLE_H_

#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLEHIDDevice.h>
#include <stdint.h>
#include <string.h>

// Standard USB HID Keyboard modifier & special key codes
static constexpr uint8_t HID_MOD_NONE   = 0x00;
static constexpr uint8_t HID_MOD_LSHIFT = 0x02;
static constexpr uint8_t HID_KEY_ENTER  = 0x28;
static constexpr uint8_t HID_KEY_BKSP   = 0x2A;
static constexpr uint8_t HID_KEY_SPACE  = 0x2C;

// Standard 8-byte Boot Keyboard HID Report Descriptor (Report ID 1)
static const uint8_t SMART_PEN_HID_REPORT_MAP[] = {
    0x05, 0x01, // USAGE_PAGE (Generic Desktop)
    0x09, 0x06, // USAGE (Keyboard)
    0xA1, 0x01, // COLLECTION (Application)
    0x85, 0x01, //   REPORT_ID (1)
    0x05, 0x07, //   USAGE_PAGE (Keyboard/Keypad)
    0x19, 0xE0, //   USAGE_MINIMUM (Left Control)
    0x29, 0xE7, //   USAGE_MAXIMUM (Right GUI)
    0x15, 0x00, //   LOGICAL_MINIMUM (0)
    0x25, 0x01, //   LOGICAL_MAXIMUM (1)
    0x75, 0x01, //   REPORT_SIZE (1)
    0x95, 0x08, //   REPORT_COUNT (8)
    0x81, 0x02, //   INPUT (Data,Var,Abs) - Modifier byte
    0x95, 0x01, //   REPORT_COUNT (1)
    0x75, 0x08, //   REPORT_SIZE (8)
    0x81, 0x01, //   INPUT (Cnst,Arr,Abs) - Reserved byte
    0x95, 0x06, //   REPORT_COUNT (6)
    0x75, 0x08, //   REPORT_SIZE (8)
    0x15, 0x00, //   LOGICAL_MINIMUM (0)
    0x25, 0x65, //   LOGICAL_MAXIMUM (101)
    0x05, 0x07, //   USAGE_PAGE (Keyboard/Keypad)
    0x19, 0x00, //   USAGE_MINIMUM (0)
    0x29, 0x65, //   USAGE_MAXIMUM (101)
    0x81, 0x00, //   INPUT (Data,Arr,Abs) - 6-key rollover array
    0xC0        // END_COLLECTION
};

// Standard Israeli QWERTY (SI 1452) HID scan codes indexed by UTF-8 second byte (0x90..0xAA)
// Maps Unicode U+05D0 (Alef) through U+05EA (Tav), including all 5 final forms
static const uint8_t HEBREW_UTF8_TO_HID[27] = {
    0x17, // 0x90 Alef  -> 't'
    0x06, // 0x91 Bet   -> 'c'
    0x07, // 0x92 Gimel -> 'd'
    0x16, // 0x93 Dalet -> 's'
    0x19, // 0x94 He    -> 'v'
    0x18, // 0x95 Vav   -> 'u'
    0x1D, // 0x96 Zayin -> 'z'
    0x0D, // 0x97 Het   -> 'j'
    0x1C, // 0x98 Tet   -> 'y'
    0x0B, // 0x99 Yod   -> 'h'
    0x0F, // 0x9A Kaf Sofit -> 'l'
    0x09, // 0x9B Kaf   -> 'f'
    0x0E, // 0x9C Lamed -> 'k'
    0x12, // 0x9D Mem Sofit -> 'o'
    0x11, // 0x9E Mem   -> 'n'
    0x0C, // 0x9F Nun Sofit -> 'i'
    0x05, // 0xA0 Nun   -> 'b'
    0x1B, // 0xA1 Samekh -> 'x'
    0x0A, // 0xA2 Ayin  -> 'g'
    0x33, // 0xA3 Pey Sofit -> ';'
    0x13, // 0xA4 Pey   -> 'p'
    0x37, // 0xA5 Tsadi Sofit -> '.'
    0x10, // 0xA6 Tsadi -> 'm'
    0x08, // 0xA7 Qof   -> 'e'
    0x15, // 0xA8 Resh  -> 'r'
    0x04, // 0xA9 Shin  -> 'a'
    0x36  // 0xAA Tav   -> ','
};

class SmartPenBleKeyboard : public BLEServerCallbacks {
public:
    void begin(const char* deviceName = "SmartPen") {
        BLEDevice::init(deviceName);
        server_ = BLEDevice::createServer();
        server_->setCallbacks(this);

        hid_ = new BLEHIDDevice(server_);
        input_ = hid_->inputReport(1);

        hid_->manufacturer()->setValue("SmartPen");
        hid_->pnp(0x02, 0xe502, 0xa111, 0x0210);
        hid_->hidInfo(0x00, 0x01);

        // Bonding is required by Android, iOS, and Windows for BLE HID keyboards
        BLESecurity* security = new BLESecurity();
        security->setAuthenticationMode(ESP_LE_AUTH_BOND);

        hid_->reportMap((uint8_t*)SMART_PEN_HID_REPORT_MAP, sizeof(SMART_PEN_HID_REPORT_MAP));
        hid_->startServices();

        BLEAdvertising* adv = server_->getAdvertising();
        adv->setAppearance(HID_KEYBOARD);
        adv->addServiceUUID(hid_->hidService()->getUUID());
        adv->start();

        hid_->setBatteryLevel(100);
    }

    bool isConnected() const { return connected_; }

    void sendKey(uint8_t keycode, uint8_t modifier = HID_MOD_NONE) {
        if (!connected_ || input_ == nullptr || keycode == 0) return;

        uint8_t report[8] = {modifier, 0x00, keycode, 0, 0, 0, 0, 0};
        input_->setValue(report, sizeof(report));
        input_->notify();
        vTaskDelay(pdMS_TO_TICKS(15));

        memset(report, 0, sizeof(report));
        input_->setValue(report, sizeof(report));
        input_->notify();
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    // Translate a predicted UTF-8 label (ASCII or Hebrew) into a HID keypress
    void sendPredictedLabel(const char* label) {
        if (!connected_ || label == nullptr || label[0] == '\0') return;

        uint8_t b0 = (uint8_t)label[0];

        // 2-byte UTF-8 Hebrew character (U+05D0..U+05EA -> 0xD7 0x90..0xAA)
        if (b0 == 0xD7 && label[1] != '\0') {
            uint8_t b1 = (uint8_t)label[1];
            if (b1 >= 0x90 && b1 <= 0xAA) {
                sendKey(HEBREW_UTF8_TO_HID[b1 - 0x90], HID_MOD_NONE);
            }
            return;
        }

        // ASCII letters and digits
        if (b0 >= 'a' && b0 <= 'z') {
            sendKey((uint8_t)(0x04 + (b0 - 'a')), HID_MOD_NONE);
        } else if (b0 >= 'A' && b0 <= 'Z') {
            sendKey((uint8_t)(0x04 + (b0 - 'A')), HID_MOD_LSHIFT);
        } else if (b0 >= '1' && b0 <= '9') {
            sendKey((uint8_t)(0x1E + (b0 - '1')), HID_MOD_NONE);
        } else if (b0 == '0') {
            sendKey(0x27, HID_MOD_NONE);
        } else if (b0 == ' ') {
            sendKey(HID_KEY_SPACE, HID_MOD_NONE);
        }
    }

    void onConnect(BLEServer* pServer) override {
        connected_ = true;
    }

    void onDisconnect(BLEServer* pServer) override {
        connected_ = false;
        // Resume advertising immediately so phone/PC can reconnect cleanly
        pServer->startAdvertising();
    }

private:
    BLEServer* server_ = nullptr;
    BLEHIDDevice* hid_ = nullptr;
    BLECharacteristic* input_ = nullptr;
    volatile bool connected_ = false;
};

#endif // TINY_PEN_BLE_H_