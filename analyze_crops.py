import asyncio
import os
import cv2
from database.session import SessionLocal
from sqlalchemy import text

async def analyze():
    async with SessionLocal() as db:
        res = await db.execute(text("""
            SELECT p.session_id, s.video_name, p.camera_name, p.tracker_id, p.person_type, 
                   e.first_name, p.identity_source, p.identity_confidence, p.entry_crop_path,
                   p.started_at, p.ended_at
            FROM person_timeline_events p 
            JOIN advanced_people_analytics_sessions s ON p.session_id = s.id 
            LEFT JOIN employees e ON p.employee_id = e.id 
            ORDER BY s.video_name, p.started_at;
        """))
        rows = res.fetchall()
        for r in rows:
            v_name, cam_name, trk_id, p_type = r[1], r[2], r[3], r[4]
            first_name, id_src, conf = r[5], r[6], r[7]
            crop_path, t_start, t_end = r[8], r[9], r[10]
            dims = "None"
            if crop_path and os.path.exists(crop_path):
                img = cv2.imread(crop_path)
                if img is not None:
                    dims = f"{img.shape[0]}x{img.shape[1]}"
            name = first_name if first_name else "Visitor"
            t1 = t_start.strftime("%H:%M:%S")
            t2 = t_end.strftime("%H:%M:%S")
            print(f"{v_name} ({cam_name}) | Trk #{trk_id}: {name} ({p_type}) | src={id_src} conf={conf:.2f} | size={dims} | {t1} -> {t2}")

if __name__ == "__main__":
    asyncio.run(analyze())
