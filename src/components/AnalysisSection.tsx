import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { FileUpload } from './FileUpload';
import { ResultDisplay } from './ResultDisplay';
import { Brain, Zap, Layers, Play } from 'lucide-react';

interface DetectionResult {
  label: 'Real' | 'Fake';
  confidence_score: number;
  processing_time?: number;
  model_type?: 'audio' | 'video' | 'fusion';
}

export const AnalysisSection = () => {
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [activeTab, setActiveTab] = useState('audio');

  // Mock API calls - replace with actual backend calls
  const analyzeAudio = async (file: File): Promise<DetectionResult> => {
    await new Promise(resolve => setTimeout(resolve, 3000)); // Simulate processing
    return {
      label: Math.random() > 0.5 ? 'Real' : 'Fake',
      confidence_score: 0.75 + Math.random() * 0.25,
      processing_time: 2.8,
      model_type: 'audio'
    };
  };

  const analyzeVideo = async (file: File): Promise<DetectionResult> => {
    await new Promise(resolve => setTimeout(resolve, 4000)); // Simulate processing
    return {
      label: Math.random() > 0.5 ? 'Real' : 'Fake',
      confidence_score: 0.70 + Math.random() * 0.30,
      processing_time: 3.5,
      model_type: 'video'
    };
  };

  const analyzeFusion = async (audioFile: File, videoFile: File): Promise<DetectionResult> => {
    await new Promise(resolve => setTimeout(resolve, 5000)); // Simulate processing
    return {
      label: Math.random() > 0.5 ? 'Real' : 'Fake',
      confidence_score: 0.80 + Math.random() * 0.20,
      processing_time: 4.2,
      model_type: 'fusion'
    };
  };

  const handleAnalysis = async (type: 'audio' | 'video' | 'fusion') => {
    setIsAnalyzing(true);
    setResult(null);

    try {
      let analysisResult: DetectionResult;
      
      switch (type) {
        case 'audio':
          if (!audioFile) return;
          analysisResult = await analyzeAudio(audioFile);
          break;
        case 'video':
          if (!videoFile) return;
          analysisResult = await analyzeVideo(videoFile);
          break;
        case 'fusion':
          if (!audioFile || !videoFile) return;
          analysisResult = await analyzeFusion(audioFile, videoFile);
          break;
        default:
          return;
      }

      setResult(analysisResult);
    } catch (error) {
      console.error('Analysis failed:', error);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="space-y-8">
      <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
        <TabsList className="grid w-full grid-cols-3 bg-card">
          <TabsTrigger value="audio" className="flex items-center gap-2">
            <Brain className="w-4 h-4" />
            Audio Analysis
          </TabsTrigger>
          <TabsTrigger value="video" className="flex items-center gap-2">
            <Play className="w-4 h-4" />
            Video Analysis
          </TabsTrigger>
          <TabsTrigger value="fusion" className="flex items-center gap-2">
            <Layers className="w-4 h-4" />
            Fusion Analysis
          </TabsTrigger>
        </TabsList>

        <TabsContent value="audio" className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Brain className="w-5 h-5 text-primary" />
                Audio Deepfake Detection
              </CardTitle>
              <p className="text-sm text-muted-foreground">
                Upload an audio file to detect deepfake using WavLM embeddings and neural classification.
              </p>
            </CardHeader>
            <CardContent className="space-y-4">
              <FileUpload
                accept=".wav,.mp3,.m4a,.flac"
                type="audio"
                onFileSelect={setAudioFile}
                disabled={isAnalyzing}
              />
              {audioFile && (
                <Button
                  variant="analyze"
                  size="lg"
                  onClick={() => handleAnalysis('audio')}
                  disabled={isAnalyzing}
                  className="w-full"
                >
                  <Zap className="w-4 h-4 mr-2" />
                  Analyze Audio
                </Button>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="video" className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Play className="w-5 h-5 text-primary" />
                Video Deepfake Detection
              </CardTitle>
              <p className="text-sm text-muted-foreground">
                Upload a video file to detect deepfake using CNN-based visual feature analysis.
              </p>
            </CardHeader>
            <CardContent className="space-y-4">
              <FileUpload
                accept=".mp4,.avi,.mov,.mkv"
                type="video"
                onFileSelect={setVideoFile}
                disabled={isAnalyzing}
              />
              {videoFile && (
                <Button
                  variant="analyze"
                  size="lg"
                  onClick={() => handleAnalysis('video')}
                  disabled={isAnalyzing}
                  className="w-full"
                >
                  <Zap className="w-4 h-4 mr-2" />
                  Analyze Video
                </Button>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="fusion" className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Layers className="w-5 h-5 text-primary" />
                Multimodal Fusion Analysis
              </CardTitle>
              <p className="text-sm text-muted-foreground">
                Upload both audio and video files for comprehensive deepfake detection using late fusion techniques.
              </p>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="grid md:grid-cols-2 gap-6">
                <div>
                  <h4 className="font-medium mb-3">Audio Component</h4>
                  <FileUpload
                    accept=".wav,.mp3,.m4a,.flac"
                    type="audio"
                    onFileSelect={setAudioFile}
                    disabled={isAnalyzing}
                  />
                </div>
                <div>
                  <h4 className="font-medium mb-3">Video Component</h4>
                  <FileUpload
                    accept=".mp4,.avi,.mov,.mkv"
                    type="video"
                    onFileSelect={setVideoFile}
                    disabled={isAnalyzing}
                  />
                </div>
              </div>
              {audioFile && videoFile && (
                <Button
                  variant="neural"
                  size="xl"
                  onClick={() => handleAnalysis('fusion')}
                  disabled={isAnalyzing}
                  className="w-full"
                >
                  <Layers className="w-5 h-5 mr-2" />
                  Perform Fusion Analysis
                </Button>
              )}
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>

      {(isAnalyzing || result) && (
        <ResultDisplay 
          result={result || { label: 'Real', confidence_score: 0 }} 
          isLoading={isAnalyzing} 
        />
      )}
    </div>
  );
};