"""
Structured, tenant-scoped PostgreSQL tools for the Vigilens AI Assistant.
Allows the LLM to understand natural language intent, invoke exact domain tools,
and synthesize friendly, non-technical responses grounded in real DB data.
"""
import datetime
import logging
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from application.sql_agent.executor import execute_query_safe

logger = logging.getLogger(__name__)


TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "get_people_dwell",
        "description": (
            "List or rank detected people (visitors, employees, or all) by dwell time or recency. "
            "Use for questions like 'top 5 visitors', 'which employee spent the most time', "
            "'who visited on 2nd September', or 'who stayed longest in Cafeteria'."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "person_type": {
                    "type": "STRING",
                    "description": "Filter by 'visitor', 'employee', or 'all'. Default 'all'.",
                },
                "date": {
                    "type": "STRING",
                    "description": "Optional date filter in YYYY-MM-DD format (e.g. '2026-09-02').",
                },
                "area": {
                    "type": "STRING",
                    "description": "Optional camera or zone name filter (e.g. 'Cafeteria', 'Reception', 'Camera 2').",
                },
                "limit": {
                    "type": "INTEGER",
                    "description": "Maximum number of people to return (e.g. 5 for 'top 5', 1 for 'who stayed longest'). Default 10.",
                },
            },
        },
    },
    {
        "name": "get_person_journey",
        "description": (
            "Retrieve the detailed camera-by-camera journey, timestamps, zones, and total dwell time "
            "for a specific person by name, partial name, or employee code (e.g. 'Harsh Khatri', 'Tushar', '114')."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "name_or_code": {
                    "type": "STRING",
                    "description": "Full or partial name or employee code (e.g. 'Harsh', 'Harsh Khatri', '114').",
                },
                "date": {
                    "type": "STRING",
                    "description": "Optional date filter in YYYY-MM-DD format.",
                },
            },
            "required": ["name_or_code"],
        },
    },
    {
        "name": "get_camera_traffic",
        "description": (
            "Get foot traffic counts, unique visitors, total events, and average dwell time per camera/zone. "
            "Use for 'which camera has highest traffic', 'busiest area', or 'camera summary'."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "date": {
                    "type": "STRING",
                    "description": "Optional date filter in YYYY-MM-DD format.",
                },
            },
        },
    },
    {
        "name": "get_activity_dates",
        "description": (
            "List dates on which people were detected, along with unique person counts, employee counts, "
            "and visitor counts per date. Use for questions like 'list dates where at least 2 people were detected' "
            "or 'which days have recordings'."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "min_people": {
                    "type": "INTEGER",
                    "description": "Minimum number of unique people detected on that date. Default 1.",
                },
            },
        },
    },
    {
        "name": "search_carried_objects",
        "description": (
            "Find people detected carrying specific objects (e.g. backpack, laptop, cell phone, bottle, suitcase)."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "object_name": {
                    "type": "STRING",
                    "description": "Object name to filter by (optional; if omitted returns all people with detected objects).",
                },
                "date": {
                    "type": "STRING",
                    "description": "Optional date filter in YYYY-MM-DD format.",
                },
                "limit": {
                    "type": "INTEGER",
                    "description": "Max records to return. Default 15.",
                },
            },
        },
    },
    {
        "name": "get_camera_transit_times",
        "description": (
            "Get configured transit/walkway times (min, average, max seconds) between camera nodes and locations "
            "(e.g. between Entry/Reception and Cafeteria/Camera 2, or Workspace cameras). "
            "Always use this for questions about transit time, travel time, or camera-to-camera links."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "area_a": {
                    "type": "STRING",
                    "description": "Optional first camera or location name (e.g. 'Cafeteria', 'Entry', 'Reception').",
                },
                "area_b": {
                    "type": "STRING",
                    "description": "Optional second camera or location name (e.g. 'Lobby', 'Workspace', 'PowerBI').",
                },
            },
        },
    },
    {
        "name": "run_readonly_sql",
        "description": (
            "Fallback tool: execute a custom read-only PostgreSQL SELECT query for complex ad-hoc questions "
            "not covered by the other tools. Always filter by tenant_id."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "sql_query": {
                    "type": "STRING",
                    "description": "Valid PostgreSQL SELECT query.",
                },
            },
            "required": ["sql_query"],
        },
    },
]


def _parse_date(date_str: Optional[str]) -> Optional[datetime.date]:
    if not date_str:
        return None
    try:
        return datetime.date.fromisoformat(str(date_str).strip()[:10])
    except ValueError:
        return None


def _serialize_rows(rows: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        for k, v in list(d.items()):
            if hasattr(v, "isoformat"):
                d[k] = v.isoformat()
            elif hasattr(v, "hex"):
                d[k] = str(v)
            elif isinstance(v, (int, float, str, bool, list, dict)) or v is None:
                pass
            else:
                d[k] = str(v)
        out.append(d)
    return out


async def execute_tool_call(
    db: AsyncSession,
    tenant_id: str,
    tool_name: str,
    args: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Executes one of the declared surveillance tools safely within tenant_id.
    Returns (rows, sql_used_for_transparency).
    """
    args = args or {}

    if tool_name == "get_people_dwell":
        person_type = str(args.get("person_type") or "all").lower()
        target_date = _parse_date(args.get("date"))
        area = str(args.get("area") or "").strip()
        limit = min(50, max(1, int(args.get("limit") or 10)))

        where_clauses = ["i.tenant_id = :tid"]
        params: Dict[str, Any] = {"tid": tenant_id, "lim": limit}

        if person_type == "visitor":
            where_clauses.append("i.is_employee = false")
        elif person_type == "employee":
            where_clauses.append("i.is_employee = true")

        if target_date:
            where_clauses.append("DATE(pte.started_at) = :target_date")
            params["target_date"] = target_date

        if area:
            where_clauses.append("(pte.camera_name ILIKE :area OR pte.zone_name ILIKE :area)")
            params["area"] = f"%{area}%"

        sql = f"""
            SELECT
                i.id AS person_id,
                COALESCE(
                    NULLIF(TRIM(i.visitor_name), ''),
                    NULLIF(TRIM(CONCAT(COALESCE(e.first_name, ''), ' ', COALESCE(e.last_name, ''))), ''),
                    CONCAT('Visitor #', SUBSTRING(i.id::text, 1, 6))
                ) AS name,
                e.employee_code,
                CASE WHEN e.id IS NOT NULL OR i.is_employee THEN 'employee' ELSE 'visitor' END AS person_type,
                COALESCE(e.photo_path, MAX(pte.entry_crop_path)) AS photo_path,
                COUNT(DISTINCT pte.camera_name) AS camera_stops_count,
                ROUND(COALESCE(SUM(EXTRACT(EPOCH FROM (pte.ended_at - pte.started_at))), 0)) AS total_dwell_seconds,
                MIN(pte.started_at) AS first_seen,
                MAX(pte.ended_at) AS last_seen,
                ARRAY_AGG(DISTINCT pte.camera_name) FILTER (WHERE pte.camera_name IS NOT NULL) AS cameras_visited
            FROM advanced_person_identities i
            LEFT JOIN employees e ON i.employee_id = e.id
            JOIN person_timeline_events pte ON pte.identity_id = i.id
            WHERE {' AND '.join(where_clauses)}
            GROUP BY i.id, i.visitor_name, e.id, e.first_name, e.last_name, e.employee_code, e.photo_path, i.is_employee
            ORDER BY total_dwell_seconds DESC
            LIMIT :lim
        """
        res = await db.execute(text(sql), params)
        return _serialize_rows(res.mappings().all()), "tool:get_people_dwell"

    if tool_name == "get_person_journey":
        q_name = str(args.get("name_or_code") or "").strip()
        target_date = _parse_date(args.get("date"))
        params: Dict[str, Any] = {"tid": tenant_id, "pat": f"%{q_name}%"}

        date_sql = ""
        if target_date:
            date_sql = "AND DATE(pte.started_at) = :target_date"
            params["target_date"] = target_date

        sql = f"""
            SELECT
                COALESCE(e.id, i.id) AS person_id,
                COALESCE(
                    NULLIF(TRIM(CONCAT(COALESCE(e.first_name, ''), ' ', COALESCE(e.last_name, ''))), ''),
                    NULLIF(TRIM(i.visitor_name), ''),
                    CONCAT('Visitor #', SUBSTRING(i.id::text, 1, 6))
                ) AS name,
                e.employee_code,
                CASE WHEN e.id IS NOT NULL OR i.is_employee THEN 'employee' ELSE 'visitor' END AS person_type,
                COALESCE(e.photo_path, pte.entry_crop_path) AS photo_path,
                pte.camera_name,
                pte.zone_name,
                pte.event_type,
                pte.started_at,
                pte.ended_at,
                ROUND(COALESCE(EXTRACT(EPOCH FROM (pte.ended_at - pte.started_at)), 0)) AS dwell_seconds,
                pte.associated_objects
            FROM person_timeline_events pte
            LEFT JOIN advanced_person_identities i ON pte.identity_id = i.id
            LEFT JOIN employees e ON (pte.employee_id = e.id OR i.employee_id = e.id)
            WHERE pte.tenant_id = :tid
              AND (
                e.first_name ILIKE :pat
                OR e.last_name ILIKE :pat
                OR CONCAT(COALESCE(e.first_name, ''), ' ', COALESCE(e.last_name, '')) ILIKE :pat
                OR e.employee_code ILIKE :pat
                OR i.visitor_name ILIKE :pat
                OR i.id::text ILIKE :pat
              )
              {date_sql}
            ORDER BY pte.started_at ASC
            LIMIT 50
        """
        res = await db.execute(text(sql), params)
        rows = _serialize_rows(res.mappings().all())

        # If no timeline events, check if enrolled employee exists
        if not rows and q_name:
            emp_sql = """
                SELECT id AS person_id,
                       TRIM(CONCAT(COALESCE(first_name, ''), ' ', COALESCE(last_name, ''))) AS name,
                       employee_code,
                       photo_path,
                       'employee' AS person_type,
                       0 AS dwell_seconds
                FROM employees
                WHERE tenant_id = :tid
                  AND (first_name ILIKE :pat OR last_name ILIKE :pat OR CONCAT(first_name, ' ', last_name) ILIKE :pat OR employee_code ILIKE :pat)
                LIMIT 5
            """
            emp_res = await db.execute(text(emp_sql), {"tid": tenant_id, "pat": f"%{q_name}%"})
            rows = _serialize_rows(emp_res.mappings().all())

        return rows, "tool:get_person_journey"

    if tool_name == "get_camera_traffic":
        target_date = _parse_date(args.get("date"))
        params: Dict[str, Any] = {"tid": tenant_id}
        date_sql = ""
        if target_date:
            date_sql = "AND DATE(pte.started_at) = :target_date"
            params["target_date"] = target_date

        sql = f"""
            SELECT
                pte.camera_name,
                COUNT(DISTINCT COALESCE(pte.identity_id::text, pte.employee_id::text, pte.tracker_id::text)) AS unique_visitors_count,
                COUNT(pte.id) AS total_events_count,
                ROUND(COALESCE(AVG(EXTRACT(EPOCH FROM (pte.ended_at - pte.started_at))), 0)) AS avg_dwell_seconds,
                ROUND(COALESCE(SUM(EXTRACT(EPOCH FROM (pte.ended_at - pte.started_at))), 0)) AS total_dwell_seconds
            FROM person_timeline_events pte
            WHERE pte.tenant_id = :tid
              {date_sql}
            GROUP BY pte.camera_name
            ORDER BY unique_visitors_count DESC, total_events_count DESC
            LIMIT 20
        """
        res = await db.execute(text(sql), params)
        return _serialize_rows(res.mappings().all()), "tool:get_camera_traffic"

    if tool_name == "get_activity_dates":
        min_people = max(1, int(args.get("min_people") or 1))
        sql = """
            SELECT
                DATE(pte.started_at) AS activity_date,
                COUNT(DISTINCT COALESCE(pte.identity_id::text, pte.employee_id::text, pte.tracker_id::text)) AS unique_people_count,
                COUNT(DISTINCT pte.employee_id) FILTER (WHERE pte.employee_id IS NOT NULL) AS employee_count,
                COUNT(DISTINCT pte.identity_id) FILTER (WHERE pte.employee_id IS NULL AND pte.identity_id IS NOT NULL) AS visitor_count,
                COUNT(pte.id) AS total_detections
            FROM person_timeline_events pte
            WHERE pte.tenant_id = :tid
            GROUP BY DATE(pte.started_at)
            HAVING COUNT(DISTINCT COALESCE(pte.identity_id::text, pte.employee_id::text, pte.tracker_id::text)) >= :min_p
            ORDER BY activity_date DESC
            LIMIT 30
        """
        res = await db.execute(text(sql), {"tid": tenant_id, "min_p": min_people})
        return _serialize_rows(res.mappings().all()), "tool:get_activity_dates"

    if tool_name == "search_carried_objects":
        obj = str(args.get("object_name") or "").strip()
        target_date = _parse_date(args.get("date"))
        limit = min(50, max(1, int(args.get("limit") or 15)))
        params: Dict[str, Any] = {"tid": tenant_id, "lim": limit}

        extra = []
        if obj:
            extra.append("pte.associated_objects::text ILIKE :obj")
            params["obj"] = f"%{obj}%"
        if target_date:
            extra.append("DATE(pte.started_at) = :target_date")
            params["target_date"] = target_date

        extra_sql = f"AND {' AND '.join(extra)}" if extra else ""
        sql = f"""
            SELECT
                i.id AS person_id,
                COALESCE(
                    NULLIF(TRIM(i.visitor_name), ''),
                    NULLIF(TRIM(CONCAT(COALESCE(e.first_name, ''), ' ', COALESCE(e.last_name, ''))), ''),
                    CONCAT('Visitor #', SUBSTRING(i.id::text, 1, 6))
                ) AS name,
                CASE WHEN e.id IS NOT NULL OR i.is_employee THEN 'employee' ELSE 'visitor' END AS person_type,
                COALESCE(e.photo_path, pte.entry_crop_path) AS photo_path,
                pte.camera_name,
                pte.associated_objects,
                pte.started_at
            FROM person_timeline_events pte
            LEFT JOIN advanced_person_identities i ON pte.identity_id = i.id
            LEFT JOIN employees e ON (pte.employee_id = e.id OR i.employee_id = e.id)
            WHERE pte.tenant_id = :tid
              AND pte.associated_objects IS NOT NULL
              AND jsonb_array_length(pte.associated_objects) > 0
              {extra_sql}
            ORDER BY pte.started_at DESC
            LIMIT :lim
        """
        res = await db.execute(text(sql), params)
        return _serialize_rows(res.mappings().all()), "tool:search_carried_objects"

    if tool_name == "get_camera_transit_times":
        sql_all = """
            SELECT
                c1.name AS from_camera,
                c1.location_label AS from_location,
                c2.name AS to_camera,
                c2.location_label AS to_location,
                l.min_transit_seconds,
                l.avg_transit_seconds,
                l.max_transit_seconds
            FROM camera_node_links l
            JOIN camera_nodes c1 ON l.from_camera_id = c1.id
            JOIN camera_nodes c2 ON l.to_camera_id = c2.id
            WHERE l.tenant_id = :tid
              AND l.is_delete = false
            ORDER BY c1.name ASC, c2.name ASC
            LIMIT 50
        """
        res = await db.execute(text(sql_all), {"tid": tenant_id})
        all_rows = _serialize_rows(res.mappings().all())

        area_a = str(args.get("area_a") or "").strip().lower()
        area_b = str(args.get("area_b") or "").strip().lower()
        if area_a or area_b:
            def _matches(row: Dict[str, Any], term: str) -> bool:
                if not term:
                    return True
                hay = " ".join([
                    str(row.get("from_camera") or ""),
                    str(row.get("from_location") or ""),
                    str(row.get("to_camera") or ""),
                    str(row.get("to_location") or ""),
                ]).lower()
                return term in hay

            filtered = [r for r in all_rows if _matches(r, area_a) and _matches(r, area_b)]
            if filtered:
                return filtered, "tool:get_camera_transit_times"

        # Return all configured links so LLM can resolve minor spelling diffs (e.g. Cafeteria vs Cafeteia)
        return all_rows, "tool:get_camera_transit_times"

    if tool_name == "run_readonly_sql":
        sql_query = str(args.get("sql_query") or "")
        rows, _ = await execute_query_safe(db, sql_query, tenant_id)
        return rows, sql_query

    return [], None
