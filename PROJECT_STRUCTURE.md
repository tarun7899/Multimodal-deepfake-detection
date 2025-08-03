# DeepFake Detection System - Project Structure

## Frontend Structure (React + TypeScript + Tailwind)

```
src/
├── assets/                      # Static assets
│   └── hero-neural.jpg         # Hero section background image
├── components/                  # Reusable components
│   ├── ui/                     # Shadcn/ui components (design system)
│   │   ├── accordion.tsx
│   │   ├── alert-dialog.tsx
│   │   ├── alert.tsx
│   │   ├── aspect-ratio.tsx
│   │   ├── avatar.tsx
│   │   ├── badge.tsx           # Status badges and labels
│   │   ├── breadcrumb.tsx
│   │   ├── button.tsx          # Enhanced with neural/analyze variants
│   │   ├── calendar.tsx
│   │   ├── card.tsx            # Main container components
│   │   ├── carousel.tsx
│   │   ├── chart.tsx
│   │   ├── checkbox.tsx
│   │   ├── collapsible.tsx
│   │   ├── command.tsx
│   │   ├── context-menu.tsx
│   │   ├── dialog.tsx
│   │   ├── drawer.tsx
│   │   ├── dropdown-menu.tsx
│   │   ├── form.tsx
│   │   ├── hover-card.tsx
│   │   ├── input-otp.tsx
│   │   ├── input.tsx
│   │   ├── label.tsx
│   │   ├── menubar.tsx
│   │   ├── navigation-menu.tsx
│   │   ├── pagination.tsx
│   │   ├── popover.tsx
│   │   ├── progress.tsx        # For confidence scores and loading
│   │   ├── radio-group.tsx
│   │   ├── resizable.tsx
│   │   ├── scroll-area.tsx
│   │   ├── select.tsx
│   │   ├── separator.tsx
│   │   ├── sheet.tsx
│   │   ├── sidebar.tsx
│   │   ├── skeleton.tsx
│   │   ├── slider.tsx
│   │   ├── sonner.tsx          # Toast notifications
│   │   ├── switch.tsx
│   │   ├── table.tsx
│   │   ├── tabs.tsx            # Analysis mode switcher
│   │   ├── textarea.tsx
│   │   ├── toast.tsx
│   │   ├── toaster.tsx
│   │   ├── toggle-group.tsx
│   │   ├── toggle.tsx
│   │   ├── tooltip.tsx
│   │   └── use-toast.ts        # Toast hook
│   ├── AnalysisSection.tsx     # Main analysis interface
│   ├── FileUpload.tsx          # Drag & drop file upload
│   └── ResultDisplay.tsx       # Detection results visualization
├── hooks/                      # Custom React hooks
│   ├── use-mobile.tsx         # Mobile detection hook
│   └── use-toast.ts           # Toast management
├── lib/                       # Utilities and helpers
│   └── utils.ts               # Utility functions (cn, etc.)
├── pages/                     # Application pages
│   ├── Index.tsx              # Main landing/app page
│   └── NotFound.tsx           # 404 error page
├── App.css                    # Component-specific styles
├── App.tsx                    # Main app component with routing
├── index.css                  # Design system & global styles
├── main.tsx                   # React app entry point
└── vite-env.d.ts             # TypeScript environment definitions

## Configuration Files
├── eslint.config.js           # ESLint configuration
├── tailwind.config.ts         # Tailwind CSS + design tokens
├── vite.config.ts             # Vite build configuration
├── tsconfig.json              # TypeScript configuration
├── tsconfig.app.json          # App-specific TypeScript config
├── tsconfig.node.json         # Node-specific TypeScript config
├── package.json               # Dependencies and scripts
├── components.json            # Shadcn/ui component configuration
└── index.html                 # HTML entry point
```

## Backend Structure (Flask + PyTorch)

```
backend/
├── app.py                     # Main Flask application
├── models/                    # AI Models and detection logic
│   ├── __init__.py
│   ├── audio_detector.py      # WavLM-based audio detection
│   ├── video_detector.py      # CNN-based video detection
│   ├── fusion_detector.py     # Multimodal fusion logic
│   ├── audio_classifier.joblib # Pre-trained audio classifier
│   ├── video_detector.pth     # Pre-trained video model weights
│   └── fusion_classifier.joblib # Pre-trained fusion classifier
├── utils/                     # Utility functions
│   ├── __init__.py
│   ├── file_handler.py        # File processing and validation
│   └── preprocessing.py       # Data preprocessing pipelines
├── uploads/                   # Temporary file storage
├── requirements.txt           # Python dependencies
└── README.md                 # Backend setup instructions
```

## Key Features & Architecture

### Frontend Features
- **Multimodal Analysis**: Audio, Video, and Fusion detection modes
- **Professional UI**: Glass morphism, neural gradients, smooth animations
- **Responsive Design**: Mobile-first design with adaptive layouts
- **Real-time Feedback**: Loading states, progress bars, and toast notifications
- **File Management**: Drag & drop uploads with file validation
- **Results Visualization**: Confidence scores, detailed breakdowns

### Design System
- **Color Palette**: HSL-based semantic color tokens
- **Gradients**: Neural network inspired gradients
- **Typography**: Professional font hierarchy
- **Shadows**: Depth and elevation system
- **Animations**: Smooth transitions and micro-interactions

### Backend Architecture
- **Modular Design**: Separate modules for each detection type
- **WavLM Integration**: Microsoft's WavLM for audio embeddings
- **CNN Pipeline**: Custom CNN for video frame analysis
- **Late Fusion**: Ensemble method combining audio and video
- **REST API**: Clean endpoints for each detection mode

## API Endpoints

### Detection Endpoints
```
POST /predict/audio     # Audio deepfake detection
POST /predict/video     # Video deepfake detection  
POST /predict/fusion    # Multimodal fusion detection
GET  /health           # Health check endpoint
```

### Request/Response Format
```typescript
// Request (FormData)
{
  file: File | Blob
}

// Response
{
  label: 'Real' | 'Fake',
  confidence_score: number,
  processing_time: number,
  model_type: 'audio' | 'video' | 'fusion'
}
```

## Technology Stack

### Frontend
- **React 18**: Modern React with hooks and context
- **TypeScript**: Type-safe development
- **Tailwind CSS**: Utility-first styling
- **Shadcn/ui**: Professional component library
- **Vite**: Fast build tool and dev server
- **React Router**: Client-side routing
- **Lucide Icons**: Consistent icon system
- **Sonner**: Toast notifications

### Backend
- **Flask**: Lightweight Python web framework
- **PyTorch**: Deep learning framework
- **Transformers**: Hugging Face model library
- **OpenCV**: Computer vision processing
- **Scikit-learn**: Traditional ML algorithms
- **NumPy**: Numerical computing

### AI Models
- **WavLM**: Microsoft's wavform language model for audio
- **CNN**: Custom convolutional neural network for video
- **Logistic Regression**: Audio feature classification
- **Random Forest**: Fusion decision making

## Development Workflow

### Frontend Development
1. Component development in `src/components/`
2. Page creation in `src/pages/`
3. Design system updates in `src/index.css`
4. Type definitions and utilities in `src/lib/`

### Backend Development
1. Model implementation in `models/`
2. Utility functions in `utils/`
3. API endpoint development in `app.py`
4. Model training and evaluation

### Integration
1. Mock API responses during frontend development
2. Real backend integration via fetch API
3. Error handling and loading states
4. Performance optimization

## Deployment Architecture

### Frontend Deployment
- Build: `npm run build`
- Static hosting: Vercel, Netlify, or AWS S3
- CDN distribution for global performance

### Backend Deployment
- Containerization: Docker for consistent environments
- Cloud hosting: AWS EC2, Google Cloud, or Azure
- Model storage: Cloud storage for large model files
- Load balancing: For high-traffic scenarios

## Security Considerations

### Frontend Security
- File type validation
- Size limits on uploads
- Content Security Policy headers
- HTTPS enforcement

### Backend Security
- Input sanitization
- File upload restrictions
- Rate limiting
- CORS configuration
- Secure file cleanup

## Performance Optimizations

### Frontend
- Code splitting and lazy loading
- Image optimization
- Bundle size optimization
- Caching strategies

### Backend
- Model caching and warm-up
- Asynchronous processing
- Database connection pooling
- GPU acceleration for inference

This architecture provides a scalable, maintainable, and professional deepfake detection system with clear separation of concerns and modern development practices.