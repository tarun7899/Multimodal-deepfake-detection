import { useLocation } from "react-router-dom";
import { useEffect } from "react";

const NotFound = () => {
  const location = useLocation();

  useEffect(() => {
    console.error(
      "404 Error: User attempted to access non-existent route:",
      location.pathname
    );
  }, [location.pathname]);

  return (
    <div
      style={{
        minHeight: '100vh',
        background: '#f5f5f7',
        padding: '24px 28px 32px',
        color: '#1d1d1f',
      }}
    >

      <header
        style={{
          background: '#ffffff',
          color: '#1d1d1f',
          padding: '28px 32px',
          borderRadius: '22px',
          boxShadow: '0 20px 40px rgba(0,0,0,0.08)',
          border: '1px solid #ededed',
          marginBottom: '26px',
        }}
      >
        <h1 style={{ margin: 0, fontSize: '36px', letterSpacing: '-0.02em', fontWeight: 750 }}>
          MULTIMODAL DEEPFAKE DETECTION
        </h1>
      </header>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: 'calc(100vh - 220px)',
        }}
      >
        <div
          style={{
            textAlign: 'center',
            background: '#ffffff',
            padding: '32px',
            borderRadius: '22px',
            border: '1px solid #ededed',
            boxShadow: '0 16px 36px rgba(0,0,0,0.10)',
            maxWidth: '520px',
            width: '100%',
          }}
        >
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: '#1d1d1f',
              color: '#ffffff',
              width: '54px',
              height: '54px',
              borderRadius: '12px',
              marginBottom: '14px',
              fontWeight: 700,
              letterSpacing: '0.08em',
              fontSize: '16px',
            }}
          >
            404
          </div>
          <h2 style={{ color: '#1d1d1f', margin: '0 0 8px', fontSize: '36px', fontWeight: 700 }}>
            Page not found
          </h2>
          <p style={{ color: '#6e6e73', margin: '0 0 16px', lineHeight: 1.6, fontSize: '20px' }}>
            The page you’re looking for doesn’t exist. Please return to the dashboard.
          </p>
          <a
            href="/"
            style={{
              display: 'inline-block',
              padding: '10px 16px',
              background: '#1d1d1f',
              color: '#ffffff',
              borderRadius: '10px',
              textDecoration: 'none',
              fontSize: '14px',
              fontWeight: 600,
            }}
          >
            Back to Dashboard
          </a>
        </div>
      </div>
    </div>
  );
};

export default NotFound;
