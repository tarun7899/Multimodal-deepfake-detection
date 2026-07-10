import { useState, useRef } from 'react';

interface FileUploadProps {
  accept: string;
  type: 'audio' | 'video';
  onFileSelect: (file: File | null) => void;
  disabled?: boolean;
}

export const FileUpload = ({ accept, type, onFileSelect, disabled }: FileUploadProps) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    onFileSelect(file);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      
      // Validate file type
      const fileExtension = '.' + file.name.split('.').pop()?.toLowerCase();
      const acceptedExtensions = accept.split(',').map(ext => ext.trim().toLowerCase());
      
      // Check if file matches accepted types (extension or MIME type)
      const hasMimeType = acceptedExtensions.some(ext => ext.includes('/*'));
      const matchesExtension = acceptedExtensions.some(ext => 
        ext === fileExtension.toLowerCase() || ext === fileExtension
      );
      const matchesMimeType = hasMimeType && (
        (type === 'video' && file.type.startsWith('video/')) ||
        (type === 'audio' && file.type.startsWith('audio/'))
      );
      
      if (!matchesExtension && !matchesMimeType) {
        const supportedFormats = accept
          .replace(/video\/\*|audio\/\*/g, '')
          .replace(/\./g, '')
          .replace(/,/g, ', ')
          .trim();
        alert(`Invalid file type. Please upload a ${type} file. Supported formats: ${supportedFormats || type + ' files'}`);
        e.target.value = ''; // Clear the input
        return;
      }
      
      // Validate file size (max 500MB for videos, 100MB for audio)
      const maxSize = type === 'video' ? 500 * 1024 * 1024 : 100 * 1024 * 1024;
      if (file.size > maxSize) {
        alert(`File is too large. Maximum size: ${type === 'video' ? '500MB' : '100MB'}`);
        e.target.value = ''; // Clear the input
        return;
      }
      
      handleFileSelect(file);
    }
  };

  const clearFile = () => {
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    onFileSelect(null);
  };

  const uploadAreaStyle: React.CSSProperties = {
    border: '2px dashed #ccc',
    borderRadius: '8px',
    padding: '30px',
    textAlign: 'center',
    backgroundColor: '#f9f9f9',
    cursor: disabled ? 'not-allowed' : 'pointer',
    opacity: disabled ? 0.6 : 1
  };

  return (
    <div>
      <div
        style={uploadAreaStyle}
        onClick={() => !disabled && fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept={accept}
          onChange={handleInputChange}
          style={{ display: 'none' }}
          disabled={disabled}
          capture={type === 'video' ? undefined : false}
        />
        
        {selectedFile ? (
          <div>
            <p style={{ fontSize: '14px', color: '#333', marginBottom: '5px', fontWeight: 'bold' }}>
              {selectedFile.name}
            </p>
            <p style={{ fontSize: '12px', color: '#666', marginBottom: '10px' }}>
              {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
            </p>
            <button
              onClick={(e) => {
                e.stopPropagation();
                clearFile();
              }}
              style={{
                padding: '6px 12px',
                fontSize: '12px',
                backgroundColor: '#f44336',
                color: 'white',
                border: 'none',
                borderRadius: '4px',
                cursor: 'pointer'
              }}
            >
              Remove
            </button>
          </div>
        ) : (
          <div>
            <p style={{ fontSize: '16px', color: '#333', marginBottom: '8px' }}>
              Click to upload {type} file
            </p>
            <p style={{ fontSize: '12px', color: '#666' }}>
              Supported: {accept.replace(/\./g, '').replace(/,/g, ', ')}
            </p>
          </div>
        )}
      </div>
    </div>
  );
};