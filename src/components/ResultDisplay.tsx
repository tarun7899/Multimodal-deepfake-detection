import { type DetectionMode } from './detectionSteps';

interface KeyFrame {
  frame_number?: number;
  start_frame?: number;
  end_frame?: number;
  confidence?: number;
  fake_probability?: number;
  frame_image?: string;
}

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
  key_frames?: KeyFrame[];
}

interface ResultDisplayProps {
  mode: DetectionMode;
  result: DetectionResult;
  isLoading?: boolean;
}

export const ResultDisplay = ({ mode, result, isLoading }: ResultDisplayProps) => {
  const isReal = result.label === 'Real';
  const fakePercentage = Math.round(result.confidence_score * 100);
  const realPercentage = 100 - fakePercentage;
  const keyFrames = result.key_frames ?? [];

  const fusionPanelStyle: React.CSSProperties = {
    backgroundColor: '#1a1a2e',
    color: '#e8e8e8',
    padding: '24px',
    borderRadius: '8px',
    marginTop: '20px',
    fontFamily: 'Consolas, "Courier New", monospace',
    lineHeight: 1.7,
  };

  const fusionSectionStyle: React.CSSProperties = {
    marginBottom: '16px',
    paddingBottom: '16px',
    borderBottom: '1px dashed #444',
  };

  const fusionTitleStyle: React.CSSProperties = {
    fontSize: '15px',
    fontWeight: 600,
    marginBottom: '8px',
    color: '#fff',
  };

  const fusionRowStyle: React.CSSProperties = {
    fontSize: '14px',
    color: '#ccc',
    marginLeft: '4px',
    overflowWrap: 'anywhere',
    wordBreak: 'break-word',
  };

  const getPredictionColor = (label: string) => {
    if (label === 'Fake') return '#f44336';
    if (label === 'Real') return '#4CAF50';
    return '#ccc';
  };

  const getAssessmentColor = (assessment: string) => {
    if (assessment === 'High Synchronization') return '#4CAF50';
    if (assessment === 'Moderate Synchronization') return '#FF9800';
    if (assessment === 'Low Synchronization') return '#f44336';
    return '#ccc';
  };

  const getDisplayConfidence = (label: 'Real' | 'Fake' | 'N/A', fakeConfidence: number) => {
    if (label === 'N/A') return 0;
    return Math.round((label === 'Fake' ? fakeConfidence : 1 - fakeConfidence) * 100);
  };

  const containerStyle: React.CSSProperties = {
    backgroundColor: '#fff',
    padding: '20px',
    borderRadius: '8px',
    border: '1px solid #ddd',
    marginTop: '20px',
  };

  const resultLabelStyle: React.CSSProperties = {
    fontSize: '24px',
    fontWeight: 'bold',
    color: isReal ? '#4CAF50' : '#f44336',
    marginBottom: '10px',
  };

  const progressBarStyle: React.CSSProperties = {
    width: '100%',
    height: '25px',
    backgroundColor: '#e0e0e0',
    borderRadius: '4px',
    marginTop: '10px',
    overflow: 'hidden',
  };

  const progressFillStyle: React.CSSProperties = {
    width: `${isReal ? realPercentage : fakePercentage}%`,
    height: '100%',
    backgroundColor: isReal ? '#4CAF50' : '#f44336',
    transition: 'width 0.3s ease',
  };

  if (isLoading) {
    return (
      <div style={mode === 'fusion' ? fusionPanelStyle : containerStyle}>
        <h3 style={{ fontSize: '18px', marginBottom: '15px', color: mode === 'fusion' ? '#fff' : '#333' }}>
          Analyzing Content...
        </h3>
        <div
          style={{
            width: '100%',
            height: '25px',
            backgroundColor: '#e0e0e0',
            borderRadius: '4px',
            overflow: 'hidden',
            position: 'relative',
          }}
        >
          <div
            style={{
              position: 'absolute',
              width: '30%',
              height: '100%',
              backgroundColor: '#4CAF50',
              animation: 'loading 1.5s infinite',
              borderRadius: '4px',
            }}
          />
        </div>
        <style>{`
          @keyframes loading {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(400%); }
          }
        `}</style>
        <p style={{ marginTop: '10px', fontSize: '14px', color: '#666' }}>
          Please wait while we analyze your file...
        </p>
      </div>
    );
  }

  if (mode === 'fusion' && result.scenario) {
    const scenario = result.scenario;
    const audioPct = getDisplayConfidence(scenario.audio_label, scenario.audio_confidence);
    const videoPct = getDisplayConfidence(scenario.video_label, scenario.video_confidence);
    const syncPct = scenario.lipsync_score == null
      ? null
      : Math.round(scenario.lipsync_score * 100);

    return (
      <div>
        <div style={fusionPanelStyle}>
          <div style={fusionSectionStyle}>
            <div style={fusionTitleStyle}>Audio Analysis</div>
            <div style={fusionRowStyle}>
              Prediction :{' '}
              <span style={{ color: getPredictionColor(scenario.audio_label) }}>
                {scenario.audio_label}
              </span>
            </div>
            <div style={fusionRowStyle}>Confidence : {audioPct}%</div>
          </div>

          <div style={fusionSectionStyle}>
            <div style={fusionTitleStyle}>Video Analysis</div>
            <div style={fusionRowStyle}>
              Prediction :{' '}
              <span style={{ color: getPredictionColor(scenario.video_label) }}>
                {scenario.video_label}
              </span>
            </div>
            <div style={fusionRowStyle}>Confidence : {videoPct}%</div>
          </div>

          <div style={fusionSectionStyle}>
            <div style={fusionTitleStyle}>Audio-Video Synchronization</div>
            {scenario.lipsync_error ? (
              <>
                <div style={fusionRowStyle}>Score : Not available</div>
                <div style={{ ...fusionRowStyle, color: '#aaa', whiteSpace: 'pre-wrap' }}>
                  Assessment : Unavailable
                </div>
                <div style={{ ...fusionRowStyle, color: '#aaa', whiteSpace: 'pre-wrap' }}>
                  Reason : {scenario.lipsync_error}
                </div>
              </>
            ) : (
              <>
                <div style={fusionRowStyle}>
                  Score : {syncPct == null ? 'Not available' : `${syncPct}%`}
                </div>
                <div style={fusionRowStyle}>
                  Assessment :{' '}
                  <span style={{ color: getAssessmentColor(scenario.lipsync_assessment ?? '') }}>
                    {scenario.lipsync_assessment ?? 'Unavailable'}
                  </span>
                </div>
              </>
            )}
          </div>

          <div style={{ marginBottom: '0' }}>
            <div style={fusionTitleStyle}>Fusion Result</div>
            <div style={fusionRowStyle}>
              Prediction :{' '}
              <span style={{ color: getPredictionColor(result.label), fontWeight: 600 }}>
                {result.label}
              </span>
            </div>
          </div>

          {result.processing_time && (
            <div style={{ marginTop: '16px', fontSize: '12px', color: '#888' }}>
              Processing time: {result.processing_time.toFixed(2)}s
            </div>
          )}
        </div>

        {keyFrames.length > 0 && (
          <div
            style={{
              marginTop: '20px',
              padding: '20px',
              border: '1px solid #e0e0e0',
              borderRadius: '8px',
              backgroundColor: '#fff',
            }}
          >
            <h4 style={{ fontSize: '18px', fontWeight: '600', color: '#333', marginBottom: '8px' }}>
              Analyzed Frames
            </h4>
            <p style={{ fontSize: '14px', color: '#666', marginBottom: '20px' }}>
              Key frames extracted and analyzed for manipulation patterns and anomalies
            </p>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(2, 1fr)',
                gap: '15px',
              }}
            >
              {keyFrames.map((frame, index) => {
                const frameNumber = frame.frame_number ?? frame.start_frame ?? index + 1;
                return (
                  <div
                    key={index}
                    style={{
                      border: '1px solid #e0e0e0',
                      borderRadius: '6px',
                      overflow: 'hidden',
                      backgroundColor: '#fafafa',
                    }}
                  >
                    {frame.frame_image ? (
                      <img
                        src={`data:image/jpeg;base64,${frame.frame_image}`}
                        alt={`Frame ${frameNumber}`}
                        style={{
                          width: '100%',
                          height: '200px',
                          objectFit: 'cover',
                          display: 'block',
                        }}
                      />
                    ) : (
                      <div
                        style={{
                          width: '100%',
                          height: '200px',
                          backgroundColor: '#e0e0e0',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          color: '#999',
                          fontSize: '14px',
                        }}
                      >
                        Frame {frameNumber}
                      </div>
                    )}
                    <div style={{ padding: '8px', fontSize: '12px', color: '#666' }}>
                      Frame {frameNumber}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div style={containerStyle}>
      <h3 style={{ fontSize: '20px', marginBottom: '15px', color: '#333' }}>Detection Result</h3>

      <div style={resultLabelStyle}>{result.label}</div>

      <div style={{ marginBottom: '15px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '5px' }}>
          <span style={{ fontSize: '14px', color: '#666' }}>Confidence Score:</span>
          <span style={{ fontSize: '14px', fontWeight: 'bold', color: '#333' }}>
            {isReal ? realPercentage : fakePercentage}%
          </span>
        </div>
        <div style={progressBarStyle}>
          <div style={progressFillStyle}></div>
        </div>
      </div>

      {/* Metrics Row - Processing time and confidence */}
      {(mode === 'video' || mode === 'fusion') && (
        <div
          style={{
            display: 'flex',
            gap: '30px',
            marginBottom: '20px',
            padding: '15px',
            backgroundColor: '#f8f9fa',
            borderRadius: '6px',
            flexWrap: 'wrap',
          }}
        >
          {result.processing_time && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <span style={{ fontSize: '12px', color: '#666', fontWeight: '500' }}>
                Processing Time
              </span>
              <span style={{ fontSize: '16px', fontWeight: '600', color: '#333' }}>
                {result.processing_time.toFixed(2)}S
              </span>
            </div>
          )}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <span style={{ fontSize: '12px', color: '#666', fontWeight: '500' }}>
              Fake Confidence
            </span>
            <span style={{ fontSize: '16px', fontWeight: '600', color: '#333' }}>
              {fakePercentage.toFixed(2)}%
            </span>
          </div>
        </div>
      )}

      {mode === 'fusion' && result.scenario && (
        <div
          style={{
            marginBottom: '20px',
            padding: '15px',
            backgroundColor: '#f8f9fa',
            borderRadius: '6px',
          }}
        >
          <h4 style={{ fontSize: '16px', fontWeight: '600', color: '#333', marginBottom: '12px' }}>
            Decision-Level Fusion
          </h4>
          <div style={{ display: 'grid', gap: '8px', fontSize: '14px', color: '#444' }}>
            <div>
              Audio Fake: {(result.scenario.audio_confidence * 100).toFixed(1)}%
              {' '}({result.scenario.audio_label})
            </div>
            <div>
              Video Fake: {(result.scenario.video_confidence * 100).toFixed(1)}%
              {' '}({result.scenario.video_label})
            </div>
            {result.scenario.lipsync_assessment && (
              <div>
                Sync: {result.scenario.lipsync_assessment}
                {result.scenario.lipsync_score == null
                  ? ' (not available)'
                  : ` (${(result.scenario.lipsync_score * 100).toFixed(1)}%)`}
              </div>
            )}
            <div style={{ fontWeight: '600', marginTop: '4px' }}>
              Average: {((result.scenario.fused_fake_score ?? result.confidence_score) * 100).toFixed(1)}%
              {' '}&rarr; Final: {result.label}
            </div>
          </div>
        </div>
      )}

      {/* Analyzed Frames Section - Clean grid like reference */}
      {(mode === 'video' || mode === 'fusion') && keyFrames.length > 0 && (
        <div
          style={{
            marginTop: '20px',
            padding: '20px',
            border: '1px solid #e0e0e0',
            borderRadius: '8px',
            backgroundColor: '#fff',
          }}
        >
          <h4 style={{ fontSize: '18px', fontWeight: '600', color: '#333', marginBottom: '8px' }}>
            Analyzed Frames
          </h4>
          <p style={{ fontSize: '14px', color: '#666', marginBottom: '20px' }}>
            Key frames extracted and analyzed for manipulation patterns and anomalies
          </p>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(2, 1fr)',
              gap: '15px',
            }}
          >
            {keyFrames.map((frame, index) => {
              const frameNumber = frame.frame_number ?? frame.start_frame ?? index + 1;
              return (
                <div
                  key={index}
                  style={{
                    border: '1px solid #e0e0e0',
                    borderRadius: '6px',
                    overflow: 'hidden',
                    backgroundColor: '#fafafa',
                  }}
                >
                  {frame.frame_image ? (
                    <img
                      src={`data:image/jpeg;base64,${frame.frame_image}`}
                      alt={`Frame ${frameNumber}`}
                      style={{
                        width: '100%',
                        height: '200px',
                        objectFit: 'cover',
                        display: 'block',
                      }}
                    />
                  ) : (
                    <div
                      style={{
                        width: '100%',
                        height: '200px',
                        backgroundColor: '#e0e0e0',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        color: '#999',
                        fontSize: '14px',
                      }}
                    >
                      Frame {frameNumber}
                    </div>
                  )}
                  <div style={{ padding: '8px', fontSize: '12px', color: '#666' }}>
                    Frame {frameNumber}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}


    </div>
  );
};
