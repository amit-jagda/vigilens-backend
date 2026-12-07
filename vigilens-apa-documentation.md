# APA — Standalone Frontend Requirements

**Project codename:** `vigilens-apa`  
**Architecture decision:** Solution 2 — Standalone Mini Next.js App

---

## 1\. Context & Background

### What this project is

Vigilens is an intelligent CCTV analytics platform. It accepts video footage from configured cameras, runs person detection and segmentation on the backend, builds face \+ appearance embeddings per individual, and surfaces rich intelligence: who visited, where they went, how long they stayed, and a natural-language Q\&A interface over all of that data.

### Why a standalone frontend

The existing `vigilens-frontend` Next.js repository contains many unrelated modules (other product areas, shared portals, etc.). These increase install size, dev-server startup time, and build time significantly. The `advanced-people-analytics` module — the page that handles camera setup, footage upload, people detection results, journey tracking, and the AI assistant — needs to be extracted into its own independently deployable Next.js application.

The backend (FastAPI \+ LangChain RAG \+ vector embedding store \+ segmentation logic) stays completely unchanged. All API contracts remain the same.

### Architecture chosen

**Solution 2: Standalone Mini Next.js App**

- New repo: `vigilens-apa`  
- Fresh Next.js app (App Router, TypeScript, Tailwind CSS)  
- `src/app/page.tsx` is the entry point — renders the full Advanced People Analytics suite  
- Only the 4 core dependency files are copied from the original repo (see Section 6\)  
- Runs on its own port (default `http://localhost:3001`) with its own isolated `node_modules`  
- Zero refactoring required — all `next/navigation`, `next/image`, App Router patterns work identically  
- Deployable as a standalone Docker container or static export

---

## 2\. Scope of This Repo

This repo covers **one product area** only:

| In scope | Out of scope |
| :---- | :---- |
| Camera workspace setup wizard | Any other module from `vigilens-frontend` |
| Footage upload \+ processing queue UI | Backend API changes |
| People list \+ person detail / journey view | Authentication provider (reuse existing JWT from backend) |
| AI Assistant (natural language Q\&A) | Native mobile apps |
| Staff enrollment admin screen | Live video streaming / real-time playback |

---

## 3\. Module Specifications

### 3.1 Module 1 — Workspace & Camera Setup

A guided, step-based wizard. First screen a new user sees after login.

#### Step 1 — Workspace creation

- Input: workspace name (required), description / address (optional)  
- Upload: floor plan image (PNG / JPG / PDF) — optional but encouraged  
- Fallback: if no floor plan uploaded, render a simple canvas where the user can draw rooms as rectangles  
- On save: `POST /workspaces`

#### Step 2 — Add cameras

Per camera, user provides:

- Camera name (e.g. `Reception Desk Cam`)  
- Area covered — free-text description  
- Entry point toggle — `Yes / No` — marks cameras where a person's identity is registered for the first time  
- Position on floor plan — drag-and-drop camera icon onto the canvas  
- Coverage zone — user draws or resizes a cone / polygon showing field of view

On save: `POST /workspaces/{id}/cameras`

#### Step 3 — Connect cameras

- All placed cameras rendered as nodes in a simple interactive graph  
- User draws edges (connections) between camera nodes to represent physical walkable paths  
- Each edge is toggleable: one-directional or bidirectional  
- Example path: `Reception → Lobby A → Meeting Corridor → Exit`  
- On save: `POST /workspaces/{id}/camera-graph` — body is an adjacency list

#### Step 4 — Review & confirm

- Summary: X cameras placed, Y connections, Z entry points  
- User can navigate back to any step  
- `POST` saves the full workspace config  
- On success: redirect to Upload Footage

---

### 3.2 Module 2 — Footage Upload & Processing

#### Upload UI

- Drag-and-drop zone — supports MP4, MKV, AVI, MOV  
- Multiple files uploadable at once  
- Per file, user assigns: camera (dropdown from workspace cameras), footage start date \+ time  
- Optional: clip start/end to process only a segment  
- Submit: `POST /footage/upload` (multipart)

#### Processing queue

Poll `GET /footage/jobs` and `GET /footage/jobs/{id}` for status.

Statuses to display, in order:

1. Queued  
2. Uploading  
3. Processing  
4. Segmenting  
5. Embedding  
6. Complete / Failed

Per job card show:

- Filename, assigned camera, file size, footage duration  
- Status badge  
- Progress bar  
- Estimated time remaining (from API response)  
- On complete: summary card — `X new people detected, Y returning, Z staff identified`  
- On failure: error message \+ retry button

>   
> **UX note:** Processing can take several minutes for long files. Show a persistent but non-blocking state. User should be able to navigate away and return — progress persists. Do not make users wait on-screen.

---

### 3.3 Module 3 — People & Journey Intelligence

#### People list

Filterable, searchable list of every person detected across all processed footage for the current workspace.

Each person card shows:

- Face thumbnail (clearest detected frame — rendered from signed URL from API)  
- Person ID (auto-assigned) or confirmed staff name  
- Classification badge: `New Visitor` / `Returning Visitor` / `Staff`  
- First seen: camera name \+ timestamp  
- Last seen: camera name \+ timestamp  
- Total time on premises  
- Number of areas visited

Filter controls:

- Classification: All / New / Returning / Staff  
- Date range picker  
- Camera filter (show only people seen on a specific camera)  
- Search by person ID or name

API: `GET /people?workspace_id=&type=&date_from=&date_to=`

#### Person detail — Journey view

Clicking a person card opens their detail view (right-side drawer or full page — Antigravity's discretion).

**Identity panel (top)**

- Best-quality face image (signed URL from API)  
- Full-body appearance thumbnail from their most recent day on premises  
- Classification badge  
- Total visit count (e.g. `Returning — 4 visits`)  
- Date range of all visits

**Journey timeline (main content)**

Vertical, ordered list of every area visited:

- Area name (derived from camera name / zone label)  
- Entry time → exit time for that area  
- Dwell time (e.g. `41 min`)  
- Visual indicator for longest stop  
- Transition arrows or connectors between stops

**Journey map overlay**

The floor plan canvas from workspace setup, with:

- Person's path drawn as a line connecting camera nodes in order  
- Each node annotated with dwell time (tooltip or inline label)  
- Animation on load to trace the path

**Visit history (returning visitors)**

- Compact list of all previous visits: date, areas visited, total time  
- Each visit expandable to see its own journey timeline

APIs:

- `GET /people/{id}` — identity, classification, thumbnail URLs  
- `GET /people/{id}/journey` — ordered list of area stops with timestamps  
- `GET /people/{id}/visits` — historical visits list

#### Staff vs visitor handling

- Staff are enrolled via the Staff Enrollment admin screen (see 3.5)  
- When a known staff member is detected, display their name and role  
- Staff journeys are tracked identically but shown with a `Staff` badge  
- New visitors: embedding registered on first appearance at any entry-point camera  
- Returning visitors: matched against embedding store on each new footage processing run

---

### 3.4 Module 4 — AI Assistant (Natural Language Q\&A)

A conversational interface allowing users to ask free-text questions about their footage data. The backend uses a LangChain RAG pipeline. The frontend is a chat UI.

#### Interface

- Full-width chat panel — message input fixed at bottom, conversation thread scrolls above  
- Suggested starter questions shown on first load:  
  - `"Who visited yesterday?"`  
  - `"How long did Person #1042 stay?"`  
  - `"Which area had the most foot traffic this week?"`  
  - `"Show me all new visitors in the last 7 days"`  
- Markdown rendering in responses (tables, bullet lists, bold names)  
- Clickable person chip in responses — navigates to that person's journey view  
- Clickable area chip in responses — highlights that zone on the floor plan  
- Conversation history maintained within the session  
- `Clear chat` button resets the session

API: `POST /assistant/query`

{

  "workspace\_id": "string",

  "question": "string",

  "session\_id": "string"

}

#### Example query categories the backend handles

| Category | Example queries |
| :---- | :---- |
| People | `"Who visited on 30 August?"` / `"List all new visitors this week"` |
| Location \+ time | `"Who was in Lobby A between 10am and 12pm?"` |
| Journey | `"Where did Person #1042 go?"` / `"Who stayed the longest yesterday?"` |
| Pattern | `"Which area is busiest on Monday mornings?"` |
| Identity | `"Has this person visited before?"` / `"When was Ravi last here?"` |

#### Response behaviour

- Conversational and concise — no raw JSON, no technical jargon in responses  
- If the system cannot answer, it says so clearly and suggests next steps (e.g. `"No footage has been processed for this date range yet"`)  
- Follow-up questions supported within the same session

---

### 3.5 Staff Enrollment (Admin screen)

A simple management screen for pre-registering known staff.

- Upload a face photo per staff member  
- Provide: name, role / department  
- API: `POST /staff` (photo \+ metadata)  
- List of enrolled staff: `GET /staff`  
- Delete a staff member: `DELETE /staff/{id}`  
- Enrolled staff appear in the People list with their name pre-filled

---

## 4\. Navigation & App Shell

### Sidebar (persistent left nav)

- **Setup** — camera wizard  
- **Upload** — footage upload \+ queue  
- **People** — people list  
- **AI Assistant** — chat interface  
- **Staff** — staff enrollment (admin)

Bottom of sidebar:

- Workspace switcher (for users managing multiple locations)  
- User avatar / account menu

### Routing (Next.js App Router)

/                     → redirect to /people (or /setup if no workspace configured)

/setup                → camera wizard (multi-step)

/upload               → footage upload \+ queue

/people               → people list

/people/\[id\]          → person detail \+ journey

/assistant            → AI chat

/staff                → staff enrollment

/login                → login page

/register             → register page

---

## 5\. Authentication

- Login and register pages (JWT issued by existing backend)  
- `POST /auth/login` → store JWT in `httpOnly` cookie or `localStorage`  
- `POST /auth/register`  
- `POST /auth/refresh` — silent token refresh  
- All API calls include `Authorization: Bearer <token>` header (via shared Axios client)  
- On `401` from any API call: redirect to `/login`  
- On first login after registration: redirect to `/setup`  
- Forgot password: `POST /auth/forgot-password` (if backend supports it)

---

## 6\. Files to Extract from `vigilens-frontend`

These four files carry over with zero modification:

| File | Destination in new repo |
| :---- | :---- |
| `src/app/advanced-people-analytics/page.tsx` | `src/app/page.tsx` (or split into route pages) |
| `src/lib/api/advancedpeopleanalytics.ts` | `src/lib/api/advancedpeopleanalytics.ts` |
| `src/lib/api/gallery.ts` | `src/lib/api/gallery.ts` |
| `src/types/advancedpeopleanalytics.ts` | `src/types/advancedpeopleanalytics.ts` |
| `src/types/gallery.ts` | `src/types/gallery.ts` |
| `src/lib/apiClient.ts` | `src/lib/apiClient.ts` |

`apiClient.ts` base URL should point to:

NEXT\_PUBLIC\_API\_BASE\_URL=http://localhost:8000/api/v1

Set via `.env.local` for dev, injected as build-time env var for production.

---

## 7\. API Surface Reference

The frontend talks exclusively to the existing FastAPI backend. Confirm exact contracts and request/response shapes with the backend team — this table shows the expected surface:

| Area | Endpoints |
| :---- | :---- |
| Auth | `POST /auth/login` · `POST /auth/register` · `POST /auth/refresh` |
| Workspaces | `GET /workspaces` · `POST /workspaces` · `GET/PUT/DELETE /workspaces/{id}` |
| Cameras | `GET/POST /workspaces/{id}/cameras` · `PUT/DELETE /cameras/{id}` |
| Camera graph | `POST /workspaces/{id}/camera-graph` |
| Footage upload | `POST /footage/upload` · `GET /footage/jobs` · `GET /footage/jobs/{id}` |
| People | `GET /people` · `GET /people/{id}` |
| Journeys | `GET /people/{id}/journey` · `GET /people/{id}/visits` |
| Staff | `GET/POST /staff` · `DELETE /staff/{id}` |
| AI assistant | `POST /assistant/query` |

> **Note:** Face thumbnails and appearance images are returned as **signed URLs** from the API. The frontend must render these directly — do not proxy, store, or cache face images locally.

---

## 8\. Tech Stack

| Layer | Choice |
| :---- | :---- |
| Framework | Next.js (App Router, latest stable) |
| Language | TypeScript |
| Styling | Tailwind CSS — use same config / design tokens as `vigilens-frontend` |
| HTTP client | Axios — copy `apiClient.ts` from existing repo |
| State management | React Context \+ `useState` / `useReducer` (no Redux unless needed) |
| Canvas (floor plan) | `react-konva` or plain HTML5 Canvas API |
| Icons | Lucide React (already used in existing repo) |
| Date handling | `date-fns` |
| Markdown rendering | `react-markdown` (for AI assistant responses) |

---

## 9\. Environment Configuration

`.env.local` (dev):

NEXT\_PUBLIC\_API\_BASE\_URL=http://localhost:8000/api/v1

NEXT\_PUBLIC\_APP\_PORT=3001

`.env.production`:

NEXT\_PUBLIC\_API\_BASE\_URL=https://api.yourproductiondomain.com/api/v1

---

## 10\. UX & Design Direction

- **Tone:** Professional, trustworthy — security product, not a playful app  
- **Primary viewport:** Desktop 1280px+. Tablet is a stretch goal  
- **Dark / light mode:** Follow the existing `vigilens-frontend` Tailwind dark theme variables for visual consistency  
- **Data density:** People list and journey view are information-dense. Design for scanning — use cards, badges, and icon \+ label pairs. Avoid walls of text  
- **Empty states:**  
  - No workspace configured → prompt to start setup wizard  
  - No footage uploaded → prompt to upload  
  - No people detected → explain processing is needed first  
  - AI chat with no data → explain what becomes available after processing  
- **Loading states:** Skeleton loaders on all list and detail views  
- **Errors:** Inline error messages (not full-page error screens) with retry CTAs  
- **Toasts:** For background events — processing complete, upload error, etc.  
- **Accessibility:** WCAG 2.1 AA minimum. All interactive elements keyboard-navigable

---

## 11\. Deliverables

- [ ] Git repository: `vigilens-apa`  
- [ ] All 5 modules implemented and wired to API  
- [ ] `.env.example` with all required variables documented  
- [ ] `README.md` with local setup instructions (`npm install`, `npm run dev`)  
- [ ] `Dockerfile` for production containerised deployment  
- [ ] `next.config.ts` configured — no unused Next.js features (no i18n, no image domains beyond what's needed for signed URLs)  
- [ ] All 6 source files from `vigilens-frontend` correctly ported with zero regression

---

## 12\. Open Questions for Kickoff

1. Does the backend team have an OpenAPI / Swagger spec to share, or do we derive contracts from the existing `advancedpeopleanalytics.ts` API client?  
2. What domain / subdomain will this app be deployed to in production? (Needed for CORS config on the backend)  
3. Are there any biometric data compliance requirements (GDPR, DPDP Act) that affect how face thumbnails are handled in the browser?  
4. Should the AI assistant session persist across browser refreshes, or is session-per-tab sufficient for now?  
5. Is multi-workspace support needed at launch, or is one workspace per account the first version?  
6. What is the status of `next/font`, `next/image`, and other Next.js-specific APIs in the existing `page.tsx` — this determines whether any adaptation is needed when porting.

