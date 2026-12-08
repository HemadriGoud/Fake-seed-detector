# 🌾 SeedDetect — Frontend

> React + Vite + Tailwind CSS frontend for the AI-Powered Seed Authenticity Verification system.

## Tech Stack

| Technology | Purpose |
|------------|---------|
| **React 18** | Component-based UI |
| **Vite** | Lightning-fast dev server & bundler |
| **Tailwind CSS** | Utility-first styling |
| **Lucide React** | Icon library |
| **Recharts** | Donut chart for batch results |

## Design System

- **Typography**: Syne (headings) + DM Sans (body) via Google Fonts
- **Colors**: Deep Green `#0F3D2E` · Leaf Green `#2ECC71` · Gold `#F4D03F` · Dark BG `#060F09`
- **Cards**: Glassmorphism with `backdrop-filter: blur(20px)` and grain texture overlay
- **Animations**: CSS-only — floating particles, shimmer text, scroll reveals, metric bar transitions

## Getting Started

```bash
# Install dependencies
npm install

# Start dev server (proxies /api → localhost:8000)
npm run dev
```

The app runs on **http://localhost:5173** by default.

> ⚠️ The FastAPI backend must be running on port 8000 for API calls to work. See the backend README for setup instructions.

## Project Structure

```
src/
├── main.jsx                  # Entry point
├── App.jsx                   # Root component & layout
├── index.css                 # Global styles, CSS variables, Tailwind directives
├── api.js                    # API service (analyzeImage, analyzeBatch, pingBackend)
└── components/
    ├── Navbar.jsx             # Fixed navbar with API status badge
    ├── Hero.jsx               # Full-viewport hero with floating particles
    ├── HowItWorks.jsx         # 4-step process cards
    ├── UploadSection.jsx      # Tab switcher: Single / Batch mode
    ├── SingleImageUpload.jsx  # Drag & drop single image upload
    ├── SingleResult.jsx       # Analysis result with metric bars & Grad-CAM
    ├── BatchUpload.jsx        # Dual drop zones + augmentation settings
    ├── BatchResult.jsx        # Summary cards, results table, donut chart
    ├── DynamicStats.jsx       # Animated stat counters
    ├── SupportedCrops.jsx     # 12-crop grid with images
    ├── TechStack.jsx          # Technology cards + evaluation rubric
    └── Footer.jsx             # Site footer
```

## API Endpoints (consumed)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Backend health check → API status badge |
| `POST` | `/api/analyze` | Single image analysis → label, scores, Grad-CAM |
| `POST` | `/api/analyze-batch` | Batch analysis → array of predictions |

## Key Features

- **Single Image Mode**: Drag & drop upload → animated bounding box scan → authenticity score with 4 metric bars + Grad-CAM heatmap overlay
- **Batch Mode**: Dual drop zones (genuine / suspect) → augmentation toggles → scrollable results table + donut chart → CSV export
- **Live API Status**: Green/red badge pings `/api/health` on mount
- **Scroll Animations**: IntersectionObserver-driven reveal with staggered delays
- **Responsive**: Mobile hamburger menu, adaptive grid layouts
