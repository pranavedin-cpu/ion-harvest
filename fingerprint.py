import numpy as np
from scipy.signal import hilbert
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os
import datetime
import csv

DEVICES = {

    # ── DJI DRONES ──────────────────────────────────
    'DJI Mini 2':                dict(f=840e3,  iq=0.017, pn=0.008, amp=1.1, drift=0.001),
    'DJI Mini 3 Pro':            dict(f=841e3,  iq=0.018, pn=0.009, amp=1.2, drift=0.001),
    'DJI Mini 4 Pro':            dict(f=842e3,  iq=0.016, pn=0.008, amp=1.2, drift=0.001),
    'DJI Mavic Air 2':           dict(f=858e3,  iq=0.022, pn=0.011, amp=1.3, drift=0.002),
    'DJI Mavic Air 2S':          dict(f=859e3,  iq=0.021, pn=0.010, amp=1.3, drift=0.002),
    'DJI Mavic 3':               dict(f=860e3,  iq=0.019, pn=0.009, amp=1.4, drift=0.001),
    'DJI Mavic 3 Classic':       dict(f=861e3,  iq=0.020, pn=0.010, amp=1.4, drift=0.001),
    'DJI Phantom 4':             dict(f=433e3,  iq=0.015, pn=0.008, amp=1.4, drift=0.001),
    'DJI Phantom 4 Pro':         dict(f=434e3,  iq=0.014, pn=0.007, amp=1.5, drift=0.001),
    'DJI FPV':                   dict(f=915e3,  iq=0.019, pn=0.010, amp=1.5, drift=0.001),
    'DJI Inspire 2':             dict(f=843e3,  iq=0.016, pn=0.008, amp=1.6, drift=0.001),
    'DJI Inspire 3':             dict(f=844e3,  iq=0.015, pn=0.007, amp=1.7, drift=0.001),
    'DJI Agras T40':             dict(f=845e3,  iq=0.013, pn=0.006, amp=2.0, drift=0.001),
    'DJI Matrice 300':           dict(f=846e3,  iq=0.012, pn=0.005, amp=2.2, drift=0.001),
    'DJI Matrice 350':           dict(f=847e3,  iq=0.011, pn=0.005, amp=2.3, drift=0.001),

    # ── OTHER DRONES ────────────────────────────────
    'Syma X5C':                  dict(f=433e3,  iq=0.055, pn=0.035, amp=1.0, drift=0.008),
    'Syma X20':                  dict(f=434e3,  iq=0.048, pn=0.030, amp=0.9, drift=0.007),
    'Syma X500':                 dict(f=435e3,  iq=0.050, pn=0.032, amp=1.0, drift=0.008),
    'FPV Racing 250mm':          dict(f=916e3,  iq=0.062, pn=0.040, amp=1.6, drift=0.010),
    'FPV Racing 5inch':          dict(f=917e3,  iq=0.065, pn=0.042, amp=1.7, drift=0.011),
    'Parrot Anafi':              dict(f=918e3,  iq=0.028, pn=0.016, amp=1.1, drift=0.003),
    'Parrot Bebop 2':            dict(f=2401e3, iq=0.030, pn=0.018, amp=1.0, drift=0.004),
    'Autel EVO 2':               dict(f=848e3,  iq=0.032, pn=0.019, amp=1.3, drift=0.004),
    'Autel EVO Nano':            dict(f=849e3,  iq=0.035, pn=0.021, amp=1.1, drift=0.004),
    'Holy Stone HS720':          dict(f=436e3,  iq=0.071, pn=0.045, amp=0.8, drift=0.012),
    'Holy Stone HS100':          dict(f=437e3,  iq=0.068, pn=0.043, amp=0.7, drift=0.011),
    'Skydio 2':                  dict(f=919e3,  iq=0.025, pn=0.014, amp=1.2, drift=0.003),
    'Skydio X2':                 dict(f=920e3,  iq=0.024, pn=0.013, amp=1.3, drift=0.003),
    'Yuneec Typhoon H':          dict(f=438e3,  iq=0.038, pn=0.022, amp=1.1, drift=0.005),
    'DIY FPV Drone':             dict(f=921e3,  iq=0.085, pn=0.055, amp=1.4, drift=0.015),
    'Military UAV':              dict(f=1200e3, iq=0.012, pn=0.006, amp=2.0, drift=0.001),
    'Surveillance Drone':        dict(f=868e3,  iq=0.020, pn=0.010, amp=1.8, drift=0.002),
    'Agricultural Drone':        dict(f=850e3,  iq=0.025, pn=0.014, amp=2.5, drift=0.002),
    'Delivery Drone':            dict(f=922e3,  iq=0.022, pn=0.012, amp=2.0, drift=0.002),
    'Tello Drone':               dict(f=2402e3, iq=0.040, pn=0.025, amp=0.6, drift=0.008),
    'Hubsan X4':                 dict(f=2403e3, iq=0.045, pn=0.028, amp=0.7, drift=0.009),

    # ── AIRCRAFT ────────────────────────────────────
    'Commercial Airliner':       dict(f=1090e3, iq=0.008, pn=0.004, amp=3.0, drift=0.001),
    'Private Jet':               dict(f=1091e3, iq=0.009, pn=0.005, amp=2.5, drift=0.001),
    'Helicopter Civil':          dict(f=121e3,  iq=0.012, pn=0.007, amp=2.2, drift=0.002),
    'Helicopter Military':       dict(f=400e3,  iq=0.010, pn=0.005, amp=2.8, drift=0.001),
    'Military Fighter Jet':      dict(f=401e3,  iq=0.007, pn=0.003, amp=3.5, drift=0.001),
    'Military Cargo Plane':      dict(f=402e3,  iq=0.008, pn=0.004, amp=3.2, drift=0.001),
    'Small Propeller Plane':     dict(f=122e3,  iq=0.015, pn=0.008, amp=1.8, drift=0.003),
    'Glider':                    dict(f=123e3,  iq=0.018, pn=0.010, amp=1.2, drift=0.004),
    'Weather Balloon':           dict(f=403e3,  iq=0.020, pn=0.010, amp=1.0, drift=0.005),
    'Hot Air Balloon':           dict(f=124e3,  iq=0.022, pn=0.012, amp=0.8, drift=0.005),
    'Airship Blimp':             dict(f=125e3,  iq=0.020, pn=0.011, amp=1.5, drift=0.003),

    # ── CARS AND VEHICLES ───────────────────────────
    'Car Key Fob Toyota':        dict(f=433100, iq=0.040, pn=0.025, amp=0.5, drift=0.010),
    'Car Key Fob Honda':         dict(f=433200, iq=0.038, pn=0.023, amp=0.5, drift=0.009),
    'Car Key Fob BMW':           dict(f=315100, iq=0.035, pn=0.020, amp=0.6, drift=0.008),
    'Car Key Fob Ford':          dict(f=315200, iq=0.042, pn=0.028, amp=0.5, drift=0.011),
    'Car Key Fob Maruti':        dict(f=433300, iq=0.044, pn=0.029, amp=0.5, drift=0.010),
    'Car Key Fob Hyundai':       dict(f=433400, iq=0.041, pn=0.026, amp=0.5, drift=0.010),
    'Car Key Fob Tata':          dict(f=433500, iq=0.043, pn=0.027, amp=0.5, drift=0.010),
    'Car Key Fob Mahindra':      dict(f=433600, iq=0.042, pn=0.027, amp=0.5, drift=0.010),
    'Truck GPS Tracker':         dict(f=1575e3, iq=0.010, pn=0.005, amp=0.8, drift=0.002),
    'Car Alarm System':          dict(f=433700, iq=0.045, pn=0.030, amp=0.7, drift=0.012),
    'OBD Dongle Bluetooth':      dict(f=2404e3, iq=0.030, pn=0.018, amp=0.4, drift=0.006),
    'Toll Tag RFID':             dict(f=915100, iq=0.025, pn=0.015, amp=0.3, drift=0.005),
    'Train Control Radio':       dict(f=457e3,  iq=0.018, pn=0.010, amp=2.5, drift=0.003),
    'Bus Tracking System':       dict(f=869e3,  iq=0.022, pn=0.013, amp=1.0, drift=0.004),
    'Hidden Vehicle Tracker':    dict(f=900100, iq=0.028, pn=0.017, amp=0.4, drift=0.006),
    'Tyre Pressure Sensor':      dict(f=433800, iq=0.050, pn=0.033, amp=0.3, drift=0.010),

    # ── MOBILE PHONES ───────────────────────────────
    'iPhone 12':                 dict(f=1800100,iq=0.009, pn=0.005, amp=1.0, drift=0.001),
    'iPhone 13':                 dict(f=1800200,iq=0.008, pn=0.004, amp=1.0, drift=0.001),
    'iPhone 14':                 dict(f=1800300,iq=0.008, pn=0.004, amp=1.0, drift=0.001),
    'iPhone 15':                 dict(f=1800400,iq=0.007, pn=0.003, amp=1.0, drift=0.001),
    'Samsung Galaxy S21':        dict(f=900200, iq=0.010, pn=0.006, amp=1.1, drift=0.002),
    'Samsung Galaxy S22':        dict(f=900300, iq=0.009, pn=0.005, amp=1.1, drift=0.002),
    'Samsung Galaxy S23':        dict(f=900400, iq=0.009, pn=0.005, amp=1.1, drift=0.002),
    'Samsung Galaxy S24':        dict(f=1800500,iq=0.008, pn=0.004, amp=1.1, drift=0.001),
    'Samsung Galaxy A54':        dict(f=900500, iq=0.011, pn=0.007, amp=1.0, drift=0.002),
    'OnePlus 11':                dict(f=900600, iq=0.010, pn=0.006, amp=1.0, drift=0.002),
    'OnePlus Nord':              dict(f=900700, iq=0.012, pn=0.007, amp=0.9, drift=0.002),
    'Xiaomi 13':                 dict(f=1800600,iq=0.011, pn=0.007, amp=1.0, drift=0.002),
    'Xiaomi Redmi Note 12':      dict(f=900800, iq=0.013, pn=0.008, amp=0.9, drift=0.003),
    'Realme 11 Pro':             dict(f=900900, iq=0.012, pn=0.008, amp=0.9, drift=0.002),
    'Vivo V29':                  dict(f=1800700,iq=0.011, pn=0.007, amp=1.0, drift=0.002),
    'Oppo Reno 10':              dict(f=1800800,iq=0.012, pn=0.007, amp=1.0, drift=0.002),
    'Basic Feature Phone':       dict(f=901000, iq=0.018, pn=0.012, amp=0.8, drift=0.005),
    'Burner Phone':              dict(f=901100, iq=0.022, pn=0.015, amp=0.7, drift=0.007),
    'Satellite Phone Iridium':   dict(f=1626e3, iq=0.009, pn=0.005, amp=1.5, drift=0.002),
    'Satellite Phone Thuraya':   dict(f=1525e3, iq=0.010, pn=0.006, amp=1.4, drift=0.002),

    # ── WIFI ROUTERS ────────────────────────────────
    'TP-Link Archer':            dict(f=2405e3, iq=0.025, pn=0.015, amp=1.5, drift=0.003),
    'Netgear Nighthawk':         dict(f=2406e3, iq=0.022, pn=0.013, amp=1.6, drift=0.003),
    'Asus RT-AX88U':             dict(f=2407e3, iq=0.020, pn=0.012, amp=1.7, drift=0.002),
    'Jio Fiber Router':          dict(f=2408e3, iq=0.026, pn=0.016, amp=1.4, drift=0.003),
    'Airtel Xstream Router':     dict(f=2409e3, iq=0.027, pn=0.016, amp=1.4, drift=0.003),
    'BSNL Broadband Router':     dict(f=2410e3, iq=0.030, pn=0.018, amp=1.3, drift=0.004),
    'Mobile Hotspot':            dict(f=2411e3, iq=0.032, pn=0.019, amp=1.2, drift=0.004),
    'Jio Hotspot':               dict(f=2412e3, iq=0.031, pn=0.019, amp=1.2, drift=0.004),
    'WiFi Repeater':             dict(f=2413e3, iq=0.028, pn=0.017, amp=1.0, drift=0.005),
    'WiFi Jammer':               dict(f=2414e3, iq=0.180, pn=0.200, amp=3.0, drift=0.020),
    'Hidden WiFi Camera':        dict(f=2415e3, iq=0.035, pn=0.022, amp=0.8, drift=0.006),
    'WiFi Pineapple Hacker':     dict(f=2416e3, iq=0.038, pn=0.024, amp=1.0, drift=0.007),

    # ── CELLULAR TOWERS ─────────────────────────────
    'Airtel 4G Tower':           dict(f=1800900,iq=0.006, pn=0.003, amp=4.0, drift=0.001),
    'Jio 4G Tower':              dict(f=700100, iq=0.007, pn=0.003, amp=4.2, drift=0.001),
    'Vi 4G Tower':               dict(f=901200, iq=0.007, pn=0.004, amp=3.8, drift=0.001),
    'BSNL 2G Tower':             dict(f=901300, iq=0.010, pn=0.006, amp=3.5, drift=0.002),
    'Airtel 5G Tower':           dict(f=700200, iq=0.005, pn=0.002, amp=4.5, drift=0.001),
    'Jio 5G Tower':              dict(f=700300, iq=0.005, pn=0.002, amp=4.8, drift=0.001),
    'Fake BTS Tower':            dict(f=901400, iq=0.045, pn=0.030, amp=2.0, drift=0.008),
    'IMSI Catcher':              dict(f=1801000,iq=0.040, pn=0.025, amp=1.5, drift=0.007),
    'Stingray Device':           dict(f=901500, iq=0.042, pn=0.028, amp=1.8, drift=0.008),

    # ── SMART HOME IOT ──────────────────────────────
    'Smart Bulb Philips Hue':    dict(f=2417e3, iq=0.033, pn=0.020, amp=0.3, drift=0.007),
    'Smart Bulb Syska':          dict(f=2418e3, iq=0.036, pn=0.022, amp=0.3, drift=0.008),
    'Smart Plug':                dict(f=2419e3, iq=0.034, pn=0.021, amp=0.4, drift=0.007),
    'Smart TV':                  dict(f=2420e3, iq=0.028, pn=0.017, amp=0.8, drift=0.005),
    'Smart AC Remote':           dict(f=433900, iq=0.048, pn=0.032, amp=0.3, drift=0.009),
    'Smart Doorbell':            dict(f=434000, iq=0.035, pn=0.022, amp=0.5, drift=0.008),
    'Smart Door Lock':           dict(f=2421e3, iq=0.036, pn=0.022, amp=0.4, drift=0.007),
    'Smart Camera Indoor':       dict(f=2422e3, iq=0.032, pn=0.019, amp=0.7, drift=0.006),
    'Smart Camera Outdoor':      dict(f=2423e3, iq=0.030, pn=0.018, amp=0.8, drift=0.006),
    'Baby Monitor':              dict(f=434100, iq=0.042, pn=0.028, amp=0.6, drift=0.009),
    'Smart Smoke Detector':      dict(f=869100, iq=0.025, pn=0.015, amp=0.3, drift=0.005),
    'Smart Thermostat':          dict(f=2424e3, iq=0.030, pn=0.018, amp=0.4, drift=0.006),
    'Smart Refrigerator':        dict(f=2425e3, iq=0.029, pn=0.017, amp=0.5, drift=0.005),
    'Smart Washing Machine':     dict(f=2426e3, iq=0.031, pn=0.019, amp=0.4, drift=0.006),
    'Amazon Echo':               dict(f=2427e3, iq=0.027, pn=0.016, amp=0.6, drift=0.005),
    'Google Home':               dict(f=2428e3, iq=0.026, pn=0.015, amp=0.6, drift=0.005),
    'Apple HomePod':             dict(f=2429e3, iq=0.025, pn=0.015, amp=0.7, drift=0.004),

    # ── INDUSTRIAL IOT ──────────────────────────────
    'Smart Electricity Meter':   dict(f=169100, iq=0.022, pn=0.012, amp=0.5, drift=0.004),
    'Smart Water Meter':         dict(f=169200, iq=0.024, pn=0.014, amp=0.4, drift=0.005),
    'Smart Gas Meter':           dict(f=169300, iq=0.023, pn=0.013, amp=0.4, drift=0.005),
    'LoRa Temperature Sensor':   dict(f=868100, iq=0.018, pn=0.010, amp=0.3, drift=0.003),
    'LoRa Humidity Sensor':      dict(f=868200, iq=0.019, pn=0.011, amp=0.3, drift=0.003),
    'LoRa Water Level Sensor':   dict(f=868300, iq=0.020, pn=0.012, amp=0.3, drift=0.004),
    'LoRa Soil Sensor':          dict(f=868400, iq=0.021, pn=0.012, amp=0.3, drift=0.004),
    'Zigbee Motion Sensor':      dict(f=868500, iq=0.025, pn=0.015, amp=0.4, drift=0.005),
    'Zigbee Door Sensor':        dict(f=868600, iq=0.026, pn=0.015, amp=0.3, drift=0.005),
    'Zigbee Light Switch':       dict(f=868700, iq=0.027, pn=0.016, amp=0.4, drift=0.005),
    'Industrial SCADA Radio':    dict(f=450100, iq=0.015, pn=0.008, amp=2.0, drift=0.003),
    'Pipeline Monitor':          dict(f=434200, iq=0.020, pn=0.012, amp=0.8, drift=0.004),
    'Power Grid Sensor':         dict(f=169400, iq=0.018, pn=0.010, amp=1.0, drift=0.003),

    # ── WEARABLES ───────────────────────────────────
    'Apple Watch Series 8':      dict(f=2430e3, iq=0.030, pn=0.018, amp=0.2, drift=0.006),
    'Apple Watch Ultra':         dict(f=2431e3, iq=0.028, pn=0.017, amp=0.3, drift=0.005),
    'Samsung Galaxy Watch':      dict(f=2432e3, iq=0.032, pn=0.019, amp=0.2, drift=0.006),
    'Fitbit Sense':              dict(f=2433e3, iq=0.035, pn=0.021, amp=0.2, drift=0.007),
    'Garmin GPS Watch':          dict(f=1575100,iq=0.015, pn=0.008, amp=0.4, drift=0.003),
    'Wireless Earbuds':          dict(f=2434e3, iq=0.038, pn=0.023, amp=0.1, drift=0.008),
    'Hearing Aid':               dict(f=2435e3, iq=0.040, pn=0.025, amp=0.1, drift=0.008),
    'Medical Alert Bracelet':    dict(f=434300, iq=0.038, pn=0.024, amp=0.2, drift=0.008),

    # ── COMPUTERS ───────────────────────────────────
    'Laptop WiFi':               dict(f=2436e3, iq=0.024, pn=0.014, amp=0.5, drift=0.004),
    'Bluetooth Keyboard':        dict(f=2437e3, iq=0.040, pn=0.025, amp=0.2, drift=0.008),
    'Bluetooth Mouse':           dict(f=2438e3, iq=0.042, pn=0.026, amp=0.1, drift=0.009),
    'Bluetooth Speaker':         dict(f=2439e3, iq=0.038, pn=0.023, amp=0.4, drift=0.008),
    'Wireless Printer':          dict(f=2440e3, iq=0.030, pn=0.018, amp=0.5, drift=0.006),
    'USB Bluetooth Dongle':      dict(f=2441e3, iq=0.045, pn=0.028, amp=0.2, drift=0.009),

    # ── MEDICAL DEVICES ─────────────────────────────
    'Hospital Patient Monitor':  dict(f=2442e3, iq=0.020, pn=0.012, amp=0.5, drift=0.004),
    'Wireless ECG Monitor':      dict(f=2443e3, iq=0.022, pn=0.013, amp=0.4, drift=0.004),
    'Insulin Pump':              dict(f=2444e3, iq=0.025, pn=0.015, amp=0.2, drift=0.005),
    'Continuous Glucose Monitor':dict(f=2445e3, iq=0.028, pn=0.017, amp=0.2, drift=0.006),
    'Pacemaker':                 dict(f=2446e3, iq=0.018, pn=0.010, amp=0.1, drift=0.003),

    # ── SECURITY DEVICES ────────────────────────────
    'CCTV Wireless Camera':      dict(f=2447e3, iq=0.029, pn=0.017, amp=0.9, drift=0.005),
    'Hidden Spy Camera':         dict(f=2448e3, iq=0.036, pn=0.022, amp=0.4, drift=0.007),
    'Security Alarm Panel':      dict(f=434400, iq=0.032, pn=0.020, amp=0.6, drift=0.007),
    'PIR Motion Sensor':         dict(f=434500, iq=0.038, pn=0.024, amp=0.3, drift=0.008),
    'Panic Button':              dict(f=434600, iq=0.040, pn=0.025, amp=0.2, drift=0.009),
    'RFID Access Card Reader':   dict(f=125100, iq=0.028, pn=0.017, amp=0.5, drift=0.006),
    'Biometric Scanner WiFi':    dict(f=2449e3, iq=0.026, pn=0.015, amp=0.4, drift=0.005),

    # ── NAVIGATION AND GPS ──────────────────────────
    'GPS Navigation Device':     dict(f=1575200,iq=0.012, pn=0.006, amp=0.6, drift=0.002),
    'Marine GPS':                dict(f=1575300,iq=0.011, pn=0.006, amp=0.7, drift=0.002),
    'Aviation GPS':              dict(f=1575400,iq=0.010, pn=0.005, amp=0.8, drift=0.002),
    'Hidden GPS Tracker':        dict(f=1575500,iq=0.015, pn=0.008, amp=0.5, drift=0.003),
    'GPS Jammer':                dict(f=1575600,iq=0.180, pn=0.220, amp=3.5, drift=0.020),
    'GLONASS Receiver':          dict(f=1602e3, iq=0.012, pn=0.007, amp=0.6, drift=0.002),

    # ── RADIO COMMUNICATIONS ────────────────────────
    'Walkie Talkie':             dict(f=446100, iq=0.035, pn=0.022, amp=1.0, drift=0.007),
    'Police Radio':              dict(f=450200, iq=0.018, pn=0.010, amp=2.5, drift=0.003),
    'Military Radio':            dict(f=403100, iq=0.012, pn=0.006, amp=3.0, drift=0.002),
    'Ham Radio VHF':             dict(f=144100, iq=0.020, pn=0.012, amp=1.5, drift=0.004),
    'Ham Radio UHF':             dict(f=432100, iq=0.019, pn=0.011, amp=1.5, drift=0.004),
    'Marine VHF Radio':          dict(f=156100, iq=0.018, pn=0.010, amp=2.0, drift=0.003),
    'CB Radio':                  dict(f=27100,  iq=0.025, pn=0.015, amp=1.8, drift=0.005),
    'PMR Radio':                 dict(f=446200, iq=0.030, pn=0.018, amp=1.0, drift=0.006),
    'Trunked Radio System':      dict(f=380100, iq=0.015, pn=0.008, amp=3.0, drift=0.002),
    'Satellite Radio':           dict(f=2338e3, iq=0.010, pn=0.005, amp=1.0, drift=0.002),

    # ── BROADCAST ───────────────────────────────────
    'FM Radio Station':          dict(f=100100, iq=0.009, pn=0.006, amp=4.2, drift=0.001),
    'AM Radio Station':          dict(f=1000,   iq=0.012, pn=0.008, amp=5.0, drift=0.001),
    'DAB Radio Station':         dict(f=220100, iq=0.008, pn=0.005, amp=4.0, drift=0.001),
    'TV Broadcast Tower':        dict(f=600100, iq=0.010, pn=0.006, amp=5.0, drift=0.001),

    # ── THREATS ─────────────────────────────────────
    'RF Jammer Wideband':        dict(f=434700, iq=0.200, pn=0.300, amp=4.0, drift=0.025),
    'GPS Jammer Vehicle':        dict(f=1575700,iq=0.185, pn=0.255, amp=3.5, drift=0.021),
    'Phone Jammer':              dict(f=901600, iq=0.190, pn=0.280, amp=3.8, drift=0.022),
    'Drone Jammer':              dict(f=2450e3, iq=0.175, pn=0.240, amp=3.2, drift=0.018),
    'WiFi Jammer Device':        dict(f=2451e3, iq=0.182, pn=0.248, amp=3.0, drift=0.019),
    'Hidden Spy Bug':            dict(f=434800, iq=0.050, pn=0.035, amp=0.3, drift=0.010),
    'Covert Audio Transmitter':  dict(f=869200, iq=0.055, pn=0.040, amp=0.4, drift=0.012),
    'Covert Video Transmitter':  dict(f=1201e3, iq=0.048, pn=0.035, amp=0.5, drift=0.010),
    'IMSI Catcher Stingray':     dict(f=901700, iq=0.042, pn=0.028, amp=1.8, drift=0.008),
    'Illegal Pirate Radio':      dict(f=100200, iq=0.060, pn=0.040, amp=1.5, drift=0.012),
    'Signal Interceptor':        dict(f=434900, iq=0.065, pn=0.045, amp=0.8, drift=0.013),

    # ── MISC ────────────────────────────────────────
    'Wireless Microphone':       dict(f=500100, iq=0.028, pn=0.016, amp=0.8, drift=0.005),
    'Wireless Guitar Pickup':    dict(f=2452e3, iq=0.035, pn=0.021, amp=0.5, drift=0.007),
    'RFID Scanner':              dict(f=125200, iq=0.030, pn=0.018, amp=0.5, drift=0.006),
    'NFC Reader':                dict(f=13560,  iq=0.025, pn=0.015, amp=0.3, drift=0.005),
    'Remote Control Toy':        dict(f=27200,  iq=0.060, pn=0.040, amp=0.5, drift=0.012),
    'Garage Door Opener':        dict(f=435000, iq=0.045, pn=0.030, amp=0.4, drift=0.010),
    'Electric Fence Controller': dict(f=435100, iq=0.050, pn=0.033, amp=0.6, drift=0.011),
    'Weather Station':           dict(f=435200, iq=0.028, pn=0.018, amp=0.4, drift=0.006),
    'Animal Tracking Collar':    dict(f=435300, iq=0.032, pn=0.020, amp=0.3, drift=0.007),
    'ISS Space Station':         dict(f=145800, iq=0.010, pn=0.005, amp=1.5, drift=0.002),
    'Weather Satellite NOAA':    dict(f=137100, iq=0.008, pn=0.004, amp=1.0, drift=0.002),
    'Unknown Device':            dict(f=600200, iq=0.100, pn=0.080, amp=1.5, drift=0.018),
}

def simulate_device(name, params, n=500):
    N = 65536
    fs = 2.4e6 # SDR sample rate
    t = np.arange(N) / fs
    rng = np.random.RandomState(hash(name) % 9999)
    samples = []
    for _ in range(n):
        drift  = params['drift'] * rng.randn()
        noise  = rng.uniform(0.02, 0.12)
        amp_v  = params['amp'] + rng.uniform(-0.05, 0.05)
        # SDR Baseband: offset from tuning center, including device drift
        baseband_offset = rng.uniform(-50000, 50000)
        freq_v = baseband_offset * (1 + drift)
        I = amp_v * np.cos(2*np.pi*freq_v*t + params['pn']*rng.randn(N))
        Q = amp_v * (1+params['iq']) * np.sin(2*np.pi*freq_v*t + params['pn']*rng.randn(N))
        n_ = noise * (rng.randn(N) + 1j*rng.randn(N))
        samples.append(I + 1j*Q + n_)
    return samples

def extract_fingerprint(iq):
    try:
        analytic  = hilbert(np.real(iq))
        amplitude = np.abs(analytic)
        phase     = np.unwrap(np.angle(analytic))
        frequency = np.diff(phase) / (2*np.pi)
        amp_mean  = float(np.mean(amplitude))
        amp_std   = float(np.std(amplitude))
        amp_skew  = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**3))
        amp_kurt  = float(np.mean(((amplitude-amp_mean)/(amp_std+1e-8))**4))
        amp_p25   = float(np.percentile(amplitude, 25))
        amp_p75   = float(np.percentile(amplitude, 75))
        amp_crest = float(np.max(amplitude)/(amp_mean+1e-8))
        amp_var   = float(np.var(amplitude))
        phase_std  = float(np.std(np.diff(phase)))
        phase_mean = float(np.mean(np.diff(phase)))
        phase_kurt = float(np.mean(((np.diff(phase)-phase_mean)/(phase_std+1e-8))**4))
        phase_skew = float(np.mean(((np.diff(phase)-phase_mean)/(phase_std+1e-8))**3))
        freq_mean = float(np.mean(frequency))
        freq_std  = float(np.std(frequency))
        freq_skew = float(np.mean(((frequency-freq_mean)/(freq_std+1e-8))**3))
        freq_kurt = float(np.mean(((frequency-freq_mean)/(freq_std+1e-8))**4))
        I = np.real(iq)
        Q = np.imag(iq)
        iq_imbalance   = float(np.mean(I**2) - np.mean(Q**2))
        iq_correlation = float(np.mean(I*Q))
        iq_ratio       = float(np.std(I)/(np.std(Q)+1e-8))
        iq_phase_err   = float(np.mean(np.abs(np.angle(I+1j*Q))))
        fft    = np.fft.fftshift(np.fft.fft(iq, n=4096))
        power  = np.abs(fft)**2
        peak   = float(np.max(power))
        mean_p = float(np.mean(power))
        ratio  = float(peak/(mean_p+1e-8))
        std_p  = float(np.std(power))
        top10  = float(np.mean(np.sort(power)[-100:]))
        top50  = float(np.mean(np.sort(power)[-50:]))
        entropy= float(-np.sum((power/np.sum(power)+1e-12)*np.log(power/np.sum(power)+1e-12)))
        return np.array([
            amp_mean, amp_std, amp_skew, amp_kurt,
            amp_p25, amp_p75, amp_crest, amp_var,
            phase_std, phase_mean, phase_kurt, phase_skew,
            freq_mean, freq_std, freq_skew, freq_kurt,
            iq_imbalance, iq_correlation, iq_ratio, iq_phase_err,
            peak, mean_p, ratio, std_p, top10, top50, entropy
        ])
    except:
        return None

def train_fingerprinter():
    print("=" * 65)
    print("   ION HARVEST - RF Fingerprint Database")
    print(f"   Total device types: {len(DEVICES)}")
    print("=" * 65)
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
    X, y = [], []
    for name, params in DEVICES.items():
        print(f"  Learning: {name}")
        for iq in simulate_device(name, params, n=150):
            f = extract_fingerprint(iq)
            if f is not None:
                X.append(f)
                y.append(name)
    X = np.array(X)
    y = np.array(y)
    print(f"\nTotal samples: {len(X)}")
    print("Training High-Speed ensemble model...")
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.1, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=10,
        random_state=42
    )
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('hgb', hgb)],
        voting='soft'
    )
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc*100:.1f}%")
    os.makedirs('models', exist_ok=True)
    joblib.dump(ensemble, 'models/fingerprint.pkl')
    joblib.dump(scaler,   'models/fingerprint_scaler.pkl')
    with open('models/device_list.txt', 'w') as f:
        for name in DEVICES.keys():
            f.write(name + '\n')
    print(f"Saved — identifies {len(DEVICES)} device types")
    return ensemble, scaler

def identify_device(iq_samples):
    if not os.path.exists('models/fingerprint.pkl'):
        train_fingerprinter()
    clf    = joblib.load('models/fingerprint.pkl')
    scaler = joblib.load('models/fingerprint_scaler.pkl')
    f = extract_fingerprint(iq_samples)
    if f is None:
        return 'Error', 0.0
    f_scaled = scaler.transform(f.reshape(1,-1))
    label    = clf.predict(f_scaled)[0]
    probs    = clf.predict_proba(f_scaled)[0]
    conf     = float(np.max(probs)*100)
    if conf < 70.0:
        label = 'Unknown Device'
    return label, conf

def log_detection(device, confidence, band, power):
    filename = 'fingerprint_log.csv'
    exists   = os.path.exists(filename)
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(['time','band','power_dbm','device','confidence'])
        writer.writerow([
            datetime.datetime.now().strftime("%H:%M:%S"),
            band, round(power,2), device, round(confidence,1)
        ])

if __name__ == '__main__':
    clf, scaler = train_fingerprinter()
    print("\nTesting...")
    print("-" * 65)
    passed = 0
    failed = 0
    for name, params in DEVICES.items():
        iq = simulate_device(name, params, n=3)[0]
        label, conf = identify_device(iq)
        status = 'PASS' if label == name else 'FAIL'
        if status == 'PASS':
            passed += 1
        else:
            failed += 1
        print(f"  [{status}] {name:<35} {label:<35} {conf:.1f}%")
    print()
    print("=" * 65)
    print(f"  PASSED  : {passed}/{passed+failed}")
    print(f"  ACCURACY: {passed/(passed+failed)*100:.1f}%")
    print(f"  DEVICES : {len(DEVICES)}")
    print("=" * 65)