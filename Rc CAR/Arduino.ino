#include <SoftwareSerial.h>

// Bluetooth module pins (HC-05/06)
SoftwareSerial BT(10, 11); // TX, RX

// Motor driver pins
const int ENA = 5; // Left motor speed (PWM)
const int ENB = 6; // Right motor speed (PWM)
const int IN1 = 7; // Left motor forward
const int IN2 = 8; // Left motor backward
const int IN3 = 9; // Right motor forward
const int IN4 = 4; // Right motor backward

// Ultrasonic sensor pins
const int trigPin = 2;
const int echoPin = 3;

// Buzzer pin
const int buzzer = 12;

// Driving state
char currentCommand = 'S';
int Speed = 180;

// Non-blocking timer variables
unsigned long lastPingTime = 0;
unsigned long lastBeepTime = 0;
const int PING_INTERVAL = 60; // Read sensor every 60ms
int currentDistance = 400;
bool obstacleAlert = false;

void setup()
{
    Serial.begin(9600);
    BT.begin(9600);

    pinMode(ENA, OUTPUT);
    pinMode(ENB, OUTPUT);
    pinMode(IN1, OUTPUT);
    pinMode(IN2, OUTPUT);
    pinMode(IN3, OUTPUT);
    pinMode(IN4, OUTPUT);

    pinMode(trigPin, OUTPUT);
    pinMode(echoPin, INPUT);
    pinMode(buzzer, OUTPUT);

    stopCar();
    noTone(buzzer);
}

void loop()
{
    // 1. Read Bluetooth Commands
    if (BT.available())
    {
        char cmd = BT.read();

        // Process speed settings
        if (cmd >= '0' && cmd <= '9')
        {
            Speed = map(cmd - '0', 0, 9, 100, 242);
            applyCurrentMotion();
        }
        else if (cmd == 'q')
        {
            Speed = 255;
            applyCurrentMotion();
        }
        else
        {
            currentCommand = cmd;
        }
    }

    // 2. Non-blocking Distance Measurement
    unsigned long now = millis();
    if (now - lastPingTime >= PING_INTERVAL)
    {
        lastPingTime = now;
        currentDistance = readDistance();
    }

    // 3. Safety Guard & Movement Logic
    if (currentCommand == 'F')
    {
        if (currentDistance <= 15)
        {
            stopCar();
            obstacleAlert = true;
        }
        else
        {
            forward();
            obstacleAlert = false;
        }
    }
    else
    {
        obstacleAlert = false;
        executeCommand(currentCommand);
    }

    // 4. Non-blocking Buzzer Alert
    if (obstacleAlert)
    {
        if (now - lastBeepTime >= 300)
        {
            tone(buzzer, 1000, 150);
            lastBeepTime = now;
        }
    }
    else
    {
        noTone(buzzer);
    }
}

// ---------------------- Distance Measurement ----------------------
int readDistance()
{
    digitalWrite(trigPin, LOW);
    delayMicroseconds(2);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);

    // Shortened 10ms timeout (~1.7m max range needed for safety cutoff)
    long duration = pulseIn(echoPin, HIGH, 10000);

    if (duration == 0)
        return 400;
    return duration * 0.034 / 2;
}

// ---------------------- Command Execution ----------------------
void executeCommand(char cmd)
{
    switch (cmd)
    {
    case 'B':
        backward();
        break;
    case 'L':
        left();
        break;
    case 'R':
        right();
        break;
    case 'S':
        stopCar();
        break;
    }
}

void applyCurrentMotion()
{
    if (currentCommand == 'F' && currentDistance > 15)
        forward();
    else if (currentCommand != 'F')
        executeCommand(currentCommand);
}

// ---------------------- Motor Functions ----------------------
void forward()
{
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, HIGH);
    analogWrite(ENA, Speed);
    analogWrite(ENB, Speed);
}

void backward()
{
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
    digitalWrite(IN3, HIGH);
    digitalWrite(IN4, LOW);
    analogWrite(ENA, Speed);
    analogWrite(ENB, Speed);
}

void left()
{
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, HIGH);
    analogWrite(ENA, Speed);
    analogWrite(ENB, Speed);
}

void right()
{
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
    digitalWrite(IN3, HIGH);
    digitalWrite(IN4, LOW);
    analogWrite(ENA, Speed);
    analogWrite(ENB, Speed);
}

void stopCar()
{
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, LOW);
    analogWrite(ENA, 0);
    analogWrite(ENB, 0);
}