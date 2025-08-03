import { Shield, Brain, Eye, Layers, Zap, Github } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { AnalysisSection } from '@/components/AnalysisSection';
import heroImage from '@/assets/hero-neural.jpg';

const Index = () => {
  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b bg-card/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-gradient-neural rounded-lg flex items-center justify-center">
                <Shield className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="font-bold text-xl">DeepFake Detector</h1>
                <p className="text-xs text-muted-foreground">AI-Powered Detection System</p>
              </div>
            </div>
            <Badge variant="outline" className="bg-primary/10">
              <Zap className="w-3 h-3 mr-1" />
              WavLM + CNN Fusion
            </Badge>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden">
        <div className="absolute inset-0">
          <img 
            src={heroImage} 
            alt="Neural Network Visualization" 
            className="w-full h-full object-cover opacity-20"
          />
          <div className="absolute inset-0 bg-gradient-to-r from-background via-background/80 to-transparent" />
        </div>
        <div className="relative container mx-auto px-4 py-20">
          <div className="max-w-3xl">
            <div className="space-y-6">
              <Badge className="bg-gradient-neural text-white shadow-neural">
                <Brain className="w-4 h-4 mr-2" />
                Advanced AI Detection
              </Badge>
              <h1 className="text-5xl font-bold leading-tight">
                Detect Deepfakes with
                <span className="bg-gradient-neural bg-clip-text text-transparent"> Neural Precision</span>
              </h1>
              <p className="text-xl text-muted-foreground leading-relaxed">
                State-of-the-art multimodal deepfake detection using WavLM audio embeddings, 
                CNN visual analysis, and late fusion techniques for comprehensive authenticity verification.
              </p>
              <div className="flex flex-wrap gap-4">
                <Button variant="neural" size="lg" className="shadow-glow">
                  <Zap className="w-5 h-5 mr-2" />
                  Start Detection
                </Button>
                <Button variant="outline" size="lg">
                  <Github className="w-5 h-5 mr-2" />
                  View Documentation
                </Button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="py-20 bg-muted/30">
        <div className="container mx-auto px-4">
          <div className="text-center mb-16">
            <h2 className="text-3xl font-bold mb-4">Advanced Detection Capabilities</h2>
            <p className="text-muted-foreground max-w-2xl mx-auto">
              Our system combines cutting-edge AI models to provide robust deepfake detection across multiple modalities.
            </p>
          </div>
          
          <div className="grid md:grid-cols-3 gap-8">
            <Card className="border-0 shadow-lg bg-card/50 backdrop-blur-sm hover:shadow-neural transition-all duration-300">
              <CardHeader>
                <div className="w-12 h-12 bg-gradient-primary rounded-lg flex items-center justify-center mb-4">
                  <Brain className="w-6 h-6 text-white" />
                </div>
                <CardTitle>Audio Analysis</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-muted-foreground">
                  Advanced WavLM embeddings extract deep audio features to detect synthetic speech patterns and voice cloning artifacts.
                </p>
                <div className="mt-4 space-y-2">
                  <Badge variant="outline" className="mr-2">WavLM</Badge>
                  <Badge variant="outline" className="mr-2">Speech Recognition</Badge>
                  <Badge variant="outline">Voice Cloning Detection</Badge>
                </div>
              </CardContent>
            </Card>

            <Card className="border-0 shadow-lg bg-card/50 backdrop-blur-sm hover:shadow-neural transition-all duration-300">
              <CardHeader>
                <div className="w-12 h-12 bg-gradient-primary rounded-lg flex items-center justify-center mb-4">
                  <Eye className="w-6 h-6 text-white" />
                </div>
                <CardTitle>Video Analysis</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-muted-foreground">
                  Convolutional Neural Networks analyze visual inconsistencies, facial artifacts, and temporal anomalies in video content.
                </p>
                <div className="mt-4 space-y-2">
                  <Badge variant="outline" className="mr-2">CNN</Badge>
                  <Badge variant="outline" className="mr-2">Face Detection</Badge>
                  <Badge variant="outline">Temporal Analysis</Badge>
                </div>
              </CardContent>
            </Card>

            <Card className="border-0 shadow-lg bg-card/50 backdrop-blur-sm hover:shadow-neural transition-all duration-300">
              <CardHeader>
                <div className="w-12 h-12 bg-gradient-neural rounded-lg flex items-center justify-center mb-4">
                  <Layers className="w-6 h-6 text-white" />
                </div>
                <CardTitle>Fusion Detection</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-muted-foreground">
                  Late fusion combines audio and video features for enhanced accuracy, detecting sophisticated multimodal deepfakes.
                </p>
                <div className="mt-4 space-y-2">
                  <Badge variant="outline" className="mr-2">Late Fusion</Badge>
                  <Badge variant="outline" className="mr-2">Multimodal</Badge>
                  <Badge variant="outline">High Accuracy</Badge>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* Analysis Section */}
      <section className="py-20">
        <div className="container mx-auto px-4">
          <div className="text-center mb-16">
            <h2 className="text-3xl font-bold mb-4">Upload & Analyze</h2>
            <p className="text-muted-foreground max-w-2xl mx-auto">
              Upload your audio or video files to get instant deepfake detection results with confidence scores.
            </p>
          </div>
          
          <div className="max-w-4xl mx-auto">
            <AnalysisSection />
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t bg-card/30 py-12">
        <div className="container mx-auto px-4">
          <div className="text-center">
            <div className="flex items-center justify-center gap-3 mb-4">
              <div className="w-8 h-8 bg-gradient-neural rounded-lg flex items-center justify-center">
                <Shield className="w-5 h-5 text-white" />
              </div>
              <span className="font-bold">DeepFake Detector</span>
            </div>
            <p className="text-sm text-muted-foreground">
              Powered by WavLM, CNN, and Advanced Fusion Techniques
            </p>
            <p className="text-xs text-muted-foreground mt-2">
              Built with React, Flask, and PyTorch
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default Index;
