import { useCallback, useMemo, useState } from 'react';
import { FileUpload } from './FileUpload';
import { ResultDisplay } from './ResultDisplay';
import type { DetectionMode } from './detectionSteps';

interface DetectionResult {
  label: 'Real' | 'Fake';
  confidence_score: number;
  processing_time?: number;
  model_type?: 'audio' | 'video' | 'fusion';
  scenario?: {
    audio_label: 'Real' | 'Fake' | 'N/A';
    audio_confidence: number;
    video_label: 'Real' | 'Fake';
    video_confidence: number;
    lipsync_assessment?: 'High Synchronization' | 'Moderate Synchronization' | 'Low Synchronization' | 'Unavailable';
    lipsync_score?: number | null;
    lipsync_fake_score?: number | null;
    lipsync_error?: string | null;
    fused_fake_score?: number;
    description: string;
  };
  key_frames?: Array<{
    frame_number?: number;
    confidence?: number;
    frame_image?: string;
  }>;
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:5000';

const isJsonResponse = (contentType: string | null) => contentType?.includes('application/json');

const handleResponse = async (response: Response) => {
  const contentType = response.headers.get('content-type');
  const payload = isJsonResponse(contentType) ? await response.json().catch(() => ({})) : {};

  if (!response.ok) {
    const errorData = payload as { error?: string; solutions?: string[] };
    let message = typeof errorData?.error === 'string'
      ? errorData.error
      : `Request failed with status ${response.status}`;
    
    // Add solutions if available
    if (errorData?.solutions && Array.isArray(errorData.solutions)) {
      message += '\n\nSolutions:\n' + errorData.solutions.join('\n');
    }
    
    throw new Error(message);
  }

  return payload as DetectionResult;
};

export const AnalysisSection = () => {
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [activeTab, setActiveTab] = useState<DetectionMode>('audio');
  const [resultMode, setResultMode] = useState<DetectionMode>('audio');

  // Reset results when tab changes
  const handleTabChange = (tab: DetectionMode) => {
    if (tab !== activeTab) {
      setActiveTab(tab);
      setResult(null); // Clear previous results
      setIsAnalyzing(false); // Stop any ongoing analysis
    }
  };

  // Reset results when audio file changes (removed or replaced)
  const handleAudioFileChange = (file: File | null) => {
    setAudioFile(file);
    // Always clear results when the file is removed
    if (file === null) {
      setResult(null);
      setIsAnalyzing(false);
      return;
    }

    // If a new file is selected, clear previous results for relevant modes
    const shouldClearResults = (resultMode === 'audio' || resultMode === 'fusion');
    if (shouldClearResults) {
      setResult(null);
      setIsAnalyzing(false);
    }
  };

  // Reset results when video file changes (removed or replaced)
  const handleVideoFileChange = (file: File | null) => {
    setVideoFile(file);
    // Always clear results when the file is removed
    if (file === null) {
      setResult(null);
      setIsAnalyzing(false);
      return;
    }

    // If a new file is selected, clear previous results for relevant modes
    const shouldClearResults = (resultMode === 'video' || resultMode === 'fusion');
    if (shouldClearResults) {
      setResult(null);
      setIsAnalyzing(false);
    }
  };

  const handleAnalysis = async (type: 'audio' | 'video' | 'fusion') => {
    if (isAnalyzing) return;

    // Capture current files so we can clear UI state later without losing request data
    const currentAudio = audioFile;
    const currentVideo = videoFile;

    const runAnalysis = async () => {
      switch (type) {
        case 'audio': {
          if (!currentAudio) throw new Error('Please upload an audio file first.');
          const formData = new FormData();
          formData.append('file', currentAudio);
          try {
            const response = await fetch(`${API_BASE_URL}/predict/audio`, {
              method: 'POST',
              body: formData,
            });
            return handleResponse(response);
          } catch (fetchError) {
            throw new Error(`Failed to connect to backend server at ${API_BASE_URL}. Please ensure the backend is running.`);
          }
        }
        case 'video': {
          if (!currentVideo) throw new Error('Please upload a video file first.');
          const formData = new FormData();
          formData.append('file', currentVideo);
          try {
            const response = await fetch(`${API_BASE_URL}/predict/video`, {
              method: 'POST',
              body: formData,
            });
            return handleResponse(response);
          } catch (fetchError) {
            throw new Error(`Failed to connect to backend server at ${API_BASE_URL}. Please ensure the backend is running.`);
          }
        }
        case 'fusion': {
          if (!currentVideo) throw new Error('Please upload a video file first.');
          const formData = new FormData();
          formData.append('video', currentVideo);
          try {
            const response = await fetch(`${API_BASE_URL}/predict/fusion`, {
              method: 'POST',
              body: formData,
            });
            return handleResponse(response);
          } catch (fetchError) {
            throw new Error(`Failed to connect to backend server at ${API_BASE_URL}. Please ensure the backend is running.`);
          }
        }
        default:
          throw new Error('Unsupported analysis type.');
      }
    };

    setIsAnalyzing(true);
    setResult(null);
    setResultMode(type);

    runAnalysis()
      .then((analysisResult) => setResult(analysisResult))
      .catch((error: Error) => {
        console.error('Analysis failed:', error);
        let errorMessage = error.message || 'Analysis failed. Please try again.';
        
        // Improve error message for network failures
        if (errorMessage.includes('Failed to fetch') || errorMessage.includes('NetworkError')) {
          errorMessage = `Cannot connect to backend server at ${API_BASE_URL}.\n\nPlease ensure the backend server is running:\n1. Open terminal\n2. Run: cd backend\n3. Run: python app.py\n\nThen try again.`;
        }
        
        // Show user-friendly error message for actual image uploads (not imageio/ffmpeg errors)
        const looksLikeImageUploadError =
          /not an image|image file|photo file|upload a photo|upload an image/i.test(errorMessage);
        const supportedFormats =
          type === 'audio'
            ? '.wav, .mp3, .m4a, .flac'
            : '.mp4, .avi, .mov, .mkv';
        const uploadLabel = type === 'audio' ? 'audio' : 'video';

        if (looksLikeImageUploadError) {
          alert(`Please upload a ${uploadLabel} file, not an image. Supported formats: ${supportedFormats}`);
        } else {
          alert(errorMessage);
        }
      })
      .finally(() => {
        setIsAnalyzing(false);
      });
  };

  const buttonStyle = useMemo<React.CSSProperties>(() => ({
    padding: '12px 24px',
    fontSize: '16px',
    backgroundColor: '#4CAF50',
    color: 'white',
    border: 'none',
    borderRadius: '4px',
    cursor: isAnalyzing ? 'not-allowed' : 'pointer',
    width: '100%',
    marginTop: '15px',
    opacity: isAnalyzing ? 0.6 : 1,
  }), [isAnalyzing]);

  const getTabButtonStyle = useCallback((tab: 'audio' | 'video' | 'fusion'): React.CSSProperties => ({
    padding: '10px 20px',
    margin: '5px',
    fontSize: '14px',
    border: '1px solid #ddd',
    backgroundColor:
      tab === 'audio'
        ? (activeTab === 'audio' ? '#4CAF50' : '#fff')
        : tab === 'video'
        ? (activeTab === 'video' ? '#2196F3' : '#fff')
        : (activeTab === 'fusion' ? '#FF9800' : '#fff'),
    color: activeTab === tab ? 'white' : '#333',
    borderRadius: '4px',
    cursor: 'pointer',
  }), [activeTab]);

  return (
    <div>
      {/* Simple Tabs */}
      <div style={{ marginBottom: '20px', borderBottom: '2px solid #ddd', paddingBottom: '10px' }}>
        <button
          style={getTabButtonStyle('audio')}
          onClick={() => handleTabChange('audio')}
        >
          Audio Analysis
        </button>
        <button
          style={getTabButtonStyle('video')}
          onClick={() => handleTabChange('video')}
        >
          Video Analysis
        </button>
        <button
          style={getTabButtonStyle('fusion')}
          onClick={() => handleTabChange('fusion')}
        >
          Fusion Analysis
        </button>
      </div>

      {/* Audio Tab */}
      {activeTab === 'audio' && (
        <div>
          <h3 style={{ fontSize: '18px', marginBottom: '10px', color: '#333' }}>Audio Deepfake Detection</h3>
          <p style={{ fontSize: '14px', color: '#666', marginBottom: '15px' }}>
            Upload an audio file (.wav, .mp3, .m4a, .flac)
          </p>
          <FileUpload
            accept=".wav,.mp3,.m4a,.flac"
            type="audio"
            onFileSelect={handleAudioFileChange}
            disabled={isAnalyzing}
          />
          {audioFile && (
            <div>
              <p style={{ marginTop: '10px', fontSize: '14px', color: '#666' }}>
                Selected: {audioFile.name}
              </p>
              <button
                style={buttonStyle}
                onClick={() => handleAnalysis('audio')}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? 'Analyzing...' : 'Analyze Audio'}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Video Tab */}
      {activeTab === 'video' && (
        <div>
          <h3 style={{ fontSize: '18px', marginBottom: '10px', color: '#333' }}>Video Deepfake Detection</h3>
          <p style={{ fontSize: '14px', color: '#666', marginBottom: '15px' }}>
            Upload a video file (.mp4, .avi, .mov, .mkv)
          </p>
          <FileUpload
            accept="video/*,.mp4,.avi,.mov,.mkv"
            type="video"
            onFileSelect={handleVideoFileChange}
            disabled={isAnalyzing}
          />
          {videoFile && (
            <div>
              <p style={{ marginTop: '10px', fontSize: '14px', color: '#666' }}>
                Selected: {videoFile.name}
              </p>
              <button
                style={{ ...buttonStyle, backgroundColor: '#2196F3' }}
                onClick={() => handleAnalysis('video')}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? 'Analyzing...' : 'Analyze Video'}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Fusion Tab */}
      {activeTab === 'fusion' && (
        <div>
          <h3 style={{ fontSize: '18px', marginBottom: '10px', color: '#333' }}>Fusion Analysis</h3>
          <p style={{ fontSize: '14px', color: '#666', marginBottom: '15px' }}>
            Upload a video file (.mp4, .avi, .mov, .mkv). Audio is extracted automatically and analyzed with AASIST, FakeFormer, and SyncNet lip-sync detection.
          </p>
          <FileUpload
            accept="video/*,.mp4,.avi,.mov,.mkv"
            type="video"
            onFileSelect={handleVideoFileChange}
            disabled={isAnalyzing}
          />
          {videoFile && (
            <div>
              <p style={{ marginTop: '10px', fontSize: '14px', color: '#666' }}>
                Selected: {videoFile.name}
              </p>
              <button
                style={{ ...buttonStyle, backgroundColor: '#FF9800' }}
                onClick={() => handleAnalysis('fusion')}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? 'Analyzing...' : 'Analyze Fusion'}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Results */}
      {(isAnalyzing || result) && (
        <ResultDisplay
          mode={resultMode}
          result={result || { label: 'Real', confidence_score: 0 }}
          isLoading={isAnalyzing}
        />
      )}
    </div>
  );
};
