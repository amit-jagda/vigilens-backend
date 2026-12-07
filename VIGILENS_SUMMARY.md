# Vigilens — Intelligent Computer Vision & Video Analytics

Vigilens is an advanced video intelligence and CCTV analytics platform that transforms standard video footage and camera feeds into actionable business insights, real-time security events, and audit logs. Powered by deep learning pipelines (including YOLO-based object detection, ByteTrack tracking, and InsightFace recognition), Vigilens eliminates the need for manual security footage review.

---

## Key Features & AI Services

Vigilens provides 22 computer vision services, grouped into 4 core operational areas:

### 1. Smart Attendance & Identity Management
* **Employee Video Attendance:** Automatically logs arrival and departure times continuously from live camera feeds.
* **Employee Database Matching:** Compares detected faces against a registered employee registry to automate check-ins (88% – 93% accuracy).
* **Group Photo Attendance:** Scans a single group photo to instantly identify and check in all present employees (91% – 95% accuracy).
* **New Visitor Registration:** Automatically creates a new visitor profile and logs face snapshots when an unknown individual is detected.
* **Repeat Visitor Tracking:** Identifies returning guests and logs their visit history.
* **Reverse Image/Face Search:** Search across hours of footage using a picture or profile to find all timestamps where a specific person appeared.

### 2. Security, Safety & Compliance
* **Activity & Anomaly Detection:** Flags suspicious events, perimeter breaches, and crowd formations with screenshots.
* **Loitering Detection:** Flags individuals lingering in designated sensitive zones longer than a set time threshold (e.g., 30 seconds).
* **Smoking Detection:** Scans for active smoking, lit cigarettes, and smoke clouds to enforce workplace safety.
* **Unattended Item Alerts:** Detects and tracks personal accessories like backpacks, handbags, and suitcases to flag potential security risks.

### 3. Traffic & People Analytics
* **Line Crossing (Entry / Exit):** Tracks directional movement across user-defined boundary lines to log entrance and exit counts.
* **Track Occupancy:** Continuously calculates real-time room headcount, peak crowd density, and space utilization rates.
* **Person Counting:** Tracks and tallies the total number of unique individuals present in a video stream.
* **Vehicle Analytics:** Detects and counts cars, trucks, motorcycles, buses, boats, and aircraft for traffic monitoring and parking management.
* **Animal Detection:** Counts and tracks livestock, domestic pets, or wild animals for perimeter and farm safety.

### 4. Custom Demographic & Asset Audits
* **Gender Classification:** Analyzes detected individuals to generate a demographic split (male/female) report.
* **Electronics & Appliances:** Tracks IT assets like laptops, TVs, mobile phones, and office electronics.
* **Furniture & Household:** Audits workspace layout and utilization by detecting chairs, tables, couches, and beds.
* **Traffic & Infrastructure:** Identifies traffic lights, fire hydrants, stop signs, and parking meters.
* **Food & Kitchen Utensils:** Tracks food inventory, beverages, and cafeteria utensils.

---

## Technical Performance Benchmarks

Vigilens is built for production-grade speed and accuracy. Below are standard benchmarks for processing **1 Minute of 1080p Video (1,800 frames)**:

| Service Category | Est. Time (1 Min Video - GPU) | Est. Time (1 Min Video - CPU) | Real-World Accuracy |
| :--- | :--- | :--- | :--- |
| **Attendance & Face Match** | 1.5 – 2.5 min | 4.0 – 7.0 min | **88.0% – 93.0%** |
| **Occupancy & Person Count** | 1.0 – 1.5 min | 2.5 – 4.5 min | **88.0% – 93.5%** |
| **Line Crossing & Entry/Exit** | 1.0 – 1.8 min | 3.0 – 5.0 min | **88.0% – 93.0%** |
| **Loitering & Intrusion** | 1.0 – 1.8 min | 3.0 – 5.0 min | **85.0% – 90.0%** |
| **Vehicle Counting** | 1.0 – 1.5 min | 2.5 – 4.5 min | **88.0% – 94.0%** |

---

## Business Benefits

1. **Drastic Time Savings:** Reduces security footage audit and review time from hours to seconds with indexed search and timeline filters.
2. **Automated PDF Reports:** Instantly export professional, structured PDF reports containing event tallies, graphs, and face crop thumbnails.
3. **Legacy Camera Compatibility:** Integrates seamlessly with existing CCTV setups and RTSP streams, requiring no expensive new camera hardware.
4. **Dual Processing Infrastructure:** Uses GPU acceleration for lightning-fast speeds, but includes CPU Celery worker support for affordable hosting flexibility.
5. **Privacy-First Design:** Supports offline processing and anonymized visitor logging.
