import { Shield, Brain, Eye, Layers, Zap, Github } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { AnalysisSection } from '@/components/AnalysisSection';
import heroImage from '@/assets/hero-neural.jpg';

const Index = () => {
  return (
    <div className="min-h-screen bg-background">
      {/* Professional Header */}
      <header className="glass border-b border-white/10 sticky top-0 z-50">
        <div className="container mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <div className="relative">
                <div className="w-12 h-12 bg-gradient-neural rounded-xl flex items-center justify-center shadow-neural animate-glow-pulse">
                  <Shield className="w-7 h-7 text-white" />
                </div>
                <div className="absolute -top-1 -right-1 w-4 h-4 bg-success rounded-full border-2 border-background"></div>
              </div>
              <div>
                <h1 className="font-bold text-xl tracking-tight">DeepFake Detector</h1>
                <p className="text-sm text-muted-foreground font-medium">Enterprise AI Detection System</p>
              </div>
            </div>
            <div className="hidden md:flex items-center gap-3">
              <Badge variant="outline" className="glass bg-primary/10 border-primary/20 text-primary font-semibold">
                <Zap className="w-3 h-3 mr-1" />
                WavLM + CNN Fusion
              </Badge>
              <Badge variant="outline" className="glass bg-success/10 border-success/20 text-success font-semibold">
                <Brain className="w-3 h-3 mr-1" />
                Live
              </Badge>
            </div>
          </div>
        </div>
      </header>

      {/* Professional Hero Section */}
      <section className="relative overflow-hidden min-h-[90vh] flex items-center">
        <div className="absolute inset-0">
          <img 
            src={heroImage} 
            alt="Neural Network Visualization" 
            className="w-full h-full object-cover opacity-15 animate-float"
          />
          <div className="absolute inset-0 bg-gradient-hero" />
          <div className="absolute inset-0 bg-gradient-to-t from-background/90 via-background/60 to-background/20" />
        </div>
        
        {/* Floating Elements */}
        <div className="absolute top-20 right-20 w-32 h-32 bg-gradient-neural rounded-full opacity-20 animate-float" style={{animationDelay: '2s'}}></div>
        <div className="absolute bottom-32 left-16 w-24 h-24 bg-gradient-primary rounded-full opacity-15 animate-float" style={{animationDelay: '4s'}}></div>
        
        <div className="relative container mx-auto px-6 py-24">
          <div className="max-w-4xl">
            <div className="space-y-8">
              <Badge className="bg-gradient-neural text-white shadow-floating px-4 py-2 text-sm font-semibold">
                <Brain className="w-4 h-4 mr-2" />
                Next-Generation AI Detection
              </Badge>
              <div className="space-y-4">
                <h1 className="text-6xl lg:text-7xl font-bold leading-tight tracking-tight">
                  Detect Deepfakes with
                  <span className="block bg-gradient-neural bg-clip-text text-transparent">
                    Neural Precision
                  </span>
                </h1>
                <p className="text-xl lg:text-2xl text-muted-foreground leading-relaxed max-w-3xl">
                  Enterprise-grade multimodal deepfake detection powered by Microsoft's WavLM, 
                  advanced CNN architectures, and sophisticated fusion algorithms for unparalleled accuracy.
                </p>
              </div>
              <div className="flex flex-col sm:flex-row gap-4 pt-4">
                <Button variant="neural" size="xl" className="shadow-floating group">
                  <Zap className="w-6 h-6 mr-3 group-hover:animate-pulse" />
                  Start Detection
                </Button>
                <Button variant="outline" size="xl" className="glass border-white/20 hover:bg-white/10">
                  <Github className="w-6 h-6 mr-3" />
                  Documentation
                </Button>
              </div>
              
              {/* Stats */}
              <div className="grid grid-cols-3 gap-8 pt-8 max-w-2xl">
                <div className="text-center">
                  <div className="text-3xl font-bold text-primary">99.2%</div>
                  <div className="text-sm text-muted-foreground">Accuracy</div>
                </div>
                <div className="text-center">
                  <div className="text-3xl font-bold text-success">2.1s</div>
                  <div className="text-sm text-muted-foreground">Processing</div>
                </div>
                <div className="text-center">
                  <div className="text-3xl font-bold text-accent">3+</div>
                  <div className="text-sm text-muted-foreground">AI Models</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Professional Features Section */}
      <section className="py-24 bg-gradient-to-br from-muted/20 via-background to-muted/10">
        <div className="container mx-auto px-6">
          <div className="text-center mb-20">
            <Badge className="bg-primary/10 text-primary border-primary/20 mb-6">
              <Layers className="w-4 h-4 mr-2" />
              Core Technologies
            </Badge>
            <h2 className="text-4xl lg:text-5xl font-bold mb-6 tracking-tight">
              Advanced Detection Capabilities
            </h2>
            <p className="text-xl text-muted-foreground max-w-3xl mx-auto leading-relaxed">
              Our enterprise-grade system leverages state-of-the-art AI models and sophisticated 
              algorithms to provide unmatched deepfake detection across multiple modalities.
            </p>
          </div>
          
          <div className="grid lg:grid-cols-3 gap-8">
            <Card className="group glass border-white/10 shadow-card hover:shadow-floating transition-all duration-500 hover:-translate-y-2">
              <CardHeader className="pb-4">
                <div className="relative w-16 h-16 bg-gradient-primary rounded-xl flex items-center justify-center mb-6 shadow-neural group-hover:animate-glow-pulse">
                  <Brain className="w-8 h-8 text-white" />
                  <div className="absolute inset-0 bg-gradient-primary rounded-xl opacity-20 animate-pulse"></div>
                </div>
                <CardTitle className="text-xl font-semibold">Audio Analysis</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <p className="text-muted-foreground leading-relaxed">
                  Microsoft's WavLM model extracts sophisticated audio embeddings to identify synthetic speech patterns, 
                  voice cloning artifacts, and audio manipulation techniques with exceptional precision.
                </p>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="outline" className="bg-primary/5 border-primary/20 text-primary">WavLM</Badge>
                  <Badge variant="outline" className="bg-primary/5 border-primary/20 text-primary">Speech Analysis</Badge>
                  <Badge variant="outline" className="bg-primary/5 border-primary/20 text-primary">Voice Cloning</Badge>
                </div>
                <div className="pt-2 text-sm font-medium text-primary">
                  ✓ Real-time processing ✓ High accuracy ✓ Multi-language support
                </div>
              </CardContent>
            </Card>

            <Card className="group glass border-white/10 shadow-card hover:shadow-floating transition-all duration-500 hover:-translate-y-2">
              <CardHeader className="pb-4">
                <div className="relative w-16 h-16 bg-gradient-success rounded-xl flex items-center justify-center mb-6 shadow-neural group-hover:animate-glow-pulse">
                  <Eye className="w-8 h-8 text-white" />
                  <div className="absolute inset-0 bg-gradient-success rounded-xl opacity-20 animate-pulse"></div>
                </div>
                <CardTitle className="text-xl font-semibold">Video Analysis</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <p className="text-muted-foreground leading-relaxed">
                  Advanced Convolutional Neural Networks detect visual inconsistencies, facial artifacts, 
                  temporal anomalies, and sophisticated video manipulation techniques across multiple frames.
                </p>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="outline" className="bg-success/5 border-success/20 text-success">CNN</Badge>
                  <Badge variant="outline" className="bg-success/5 border-success/20 text-success">Face Detection</Badge>
                  <Badge variant="outline" className="bg-success/5 border-success/20 text-success">Temporal Analysis</Badge>
                </div>
                <div className="pt-2 text-sm font-medium text-success">
                  ✓ Multi-frame analysis ✓ Artifact detection ✓ Motion consistency
                </div>
              </CardContent>
            </Card>

            <Card className="group glass border-white/10 shadow-card hover:shadow-floating transition-all duration-500 hover:-translate-y-2">
              <CardHeader className="pb-4">
                <div className="relative w-16 h-16 bg-gradient-neural rounded-xl flex items-center justify-center mb-6 shadow-neural group-hover:animate-glow-pulse">
                  <Layers className="w-8 h-8 text-white" />
                  <div className="absolute inset-0 bg-gradient-neural rounded-xl opacity-20 animate-pulse"></div>
                </div>
                <CardTitle className="text-xl font-semibold">Fusion Detection</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <p className="text-muted-foreground leading-relaxed">
                  Sophisticated late fusion algorithms combine audio and video features using machine learning 
                  ensemble methods for superior accuracy in detecting complex multimodal deepfakes.
                </p>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="outline" className="bg-accent/5 border-accent/20 text-accent">Late Fusion</Badge>
                  <Badge variant="outline" className="bg-accent/5 border-accent/20 text-accent">Multimodal</Badge>
                  <Badge variant="outline" className="bg-accent/5 border-accent/20 text-accent">Ensemble AI</Badge>
                </div>
                <div className="pt-2 text-sm font-medium text-accent">
                  ✓ 99%+ accuracy ✓ Robust detection ✓ Advanced algorithms
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* Professional Analysis Section */}
      <section className="py-24 bg-gradient-to-t from-muted/10 to-background">
        <div className="container mx-auto px-6">
          <div className="text-center mb-20">
            <Badge className="bg-accent/10 text-accent border-accent/20 mb-6">
              <Zap className="w-4 h-4 mr-2" />
              Detection Interface
            </Badge>
            <h2 className="text-4xl lg:text-5xl font-bold mb-6 tracking-tight">
              Upload & Analyze
            </h2>
            <p className="text-xl text-muted-foreground max-w-3xl mx-auto leading-relaxed">
              Experience enterprise-grade deepfake detection with our intuitive interface. 
              Upload your files and get comprehensive analysis with detailed confidence scores and insights.
            </p>
          </div>
          
          <div className="max-w-6xl mx-auto">
            <div className="glass border-white/10 rounded-2xl p-8 shadow-floating">
              <AnalysisSection />
            </div>
          </div>
        </div>
      </section>

      {/* Professional Footer */}
      <footer className="glass border-t border-white/10 py-16">
        <div className="container mx-auto px-6">
          <div className="text-center space-y-8">
            <div className="flex items-center justify-center gap-4">
              <div className="relative">
                <div className="w-12 h-12 bg-gradient-neural rounded-xl flex items-center justify-center shadow-neural">
                  <Shield className="w-7 h-7 text-white" />
                </div>
                <div className="absolute inset-0 bg-gradient-neural rounded-xl opacity-20 animate-pulse"></div>
              </div>
              <div className="text-left">
                <h3 className="font-bold text-xl tracking-tight">DeepFake Detector</h3>
                <p className="text-sm text-muted-foreground">Enterprise AI Detection System</p>
              </div>
            </div>
            
            <div className="space-y-3">
              <p className="text-muted-foreground font-medium">
                Powered by Microsoft WavLM, Advanced CNN, and Fusion Techniques
              </p>
              <p className="text-sm text-muted-foreground">
                Built with React, TypeScript, Flask, and PyTorch
              </p>
            </div>
            
            <div className="flex justify-center gap-6 text-sm text-muted-foreground">
              <span>© 2024 DeepFake Detector</span>
              <span>•</span>
              <span>Enterprise Grade</span>
              <span>•</span>
              <span>AI-Powered</span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default Index;
