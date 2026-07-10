import { AnalysisSection } from '@/components/AnalysisSection';

const Index = () => {
  return (
    <div
      style={{
        minHeight: '100vh',
        background: '#f5f5f7',
        padding: '32px 28px',
        color: '#1d1d1f',
      }}
    >

      {/* Top Bar */}
      <header
        style={{
          background: '#ffffff',
          color: '#1d1d1f',
          padding: '28px 32px',
          borderRadius: '22px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '20px',
          boxShadow: '0 20px 40px rgba(0,0,0,0.08)',
          border: '1px solid #ededed',
          marginBottom: '26px',
        }}
      >
        <div>
          <h1
            style={{
              margin: 0,
              fontSize: '26px',
              letterSpacing: '0.01em',
              fontWeight: 800,
            }}
          >
            MULTIMODAL DEEPFAKE DETECTION
          </h1>
          <p
            style={{
              margin: '6px 0 0',
              fontSize: '15px',
              color: '#6e6e73',
              letterSpacing: '0',
            }}
          >
            Upload audio or video files to check if they are real or fake
          </p>
        </div>
        <div
          style={{
            background: '#f5f5f7',
            padding: '10px 16px',
            borderRadius: '12px',
            fontSize: '13px',
            color: '#1d1d1f',
            border: '1px solid #ededed',
            boxShadow: '0 8px 18px rgba(0,0,0,0.08)',
            whiteSpace: 'nowrap',
          }}
        >
          Secure workspace • Real-time analysis
        </div>
      </header>

      <main style={{ maxWidth: '1200px', margin: '0 auto' }}>
        {/* Main Analysis Panel */}
        <div
          style={{
            background: '#ffffff',
            padding: '32px',
            borderRadius: '22px',
            border: '1px solid #ededed',
            boxShadow: '0 16px 36px rgba(0,0,0,0.10)',
          }}
        >
          <AnalysisSection />
        </div>

      </main>
    </div>
  );
};

export default Index;
