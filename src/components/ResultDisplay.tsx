import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Shield, AlertTriangle, CheckCircle, Activity } from 'lucide-react';
import { cn } from '@/lib/utils';

interface DetectionResult {
  label: 'Real' | 'Fake';
  confidence_score: number;
  processing_time?: number;
  model_type?: 'audio' | 'video' | 'fusion';
}

interface ResultDisplayProps {
  result: DetectionResult;
  isLoading?: boolean;
}

export const ResultDisplay = ({ result, isLoading }: ResultDisplayProps) => {
  const isReal = result.label === 'Real';
  const confidencePercentage = Math.round(result.confidence_score * 100);
  
  const getResultColor = () => {
    if (isReal) {
      return confidencePercentage >= 80 ? 'success' : 'warning';
    } else {
      return confidencePercentage >= 80 ? 'destructive' : 'warning';
    }
  };

  const getResultIcon = () => {
    const color = getResultColor();
    const iconClass = "w-8 h-8";
    
    switch (color) {
      case 'success':
        return <CheckCircle className={cn(iconClass, "text-success")} />;
      case 'warning':
        return <AlertTriangle className={cn(iconClass, "text-warning")} />;
      case 'destructive':
        return <Shield className={cn(iconClass, "text-destructive")} />;
      default:
        return <Activity className={cn(iconClass, "text-primary")} />;
    }
  };

  const getResultDescription = () => {
    if (isReal) {
      if (confidencePercentage >= 80) {
        return "Content appears to be authentic with high confidence.";
      } else {
        return "Content likely authentic, but with some uncertainty.";
      }
    } else {
      if (confidencePercentage >= 80) {
        return "Content detected as deepfake with high confidence.";
      } else {
        return "Potential deepfake detected, but with some uncertainty.";
      }
    }
  };

  if (isLoading) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Activity className="w-5 h-5 animate-spin" />
            Analyzing Content...
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <div className="h-4 bg-muted rounded animate-pulse" />
            <div className="h-4 bg-muted rounded animate-pulse w-3/4" />
          </div>
          <Progress value={undefined} className="animate-scan" />
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            {getResultIcon()}
            <span>Detection Result</span>
          </div>
          <Badge
            variant={isReal ? "default" : "destructive"}
            className={cn(
              "text-sm font-semibold",
              isReal 
                ? "bg-gradient-success" 
                : "bg-gradient-danger"
            )}
          >
            {result.label}
          </Badge>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <div>
          <p className="text-sm text-muted-foreground mb-4">
            {getResultDescription()}
          </p>
        </div>

        <div className="space-y-3">
          <div className="flex justify-between items-center">
            <span className="text-sm font-medium">Confidence Score</span>
            <span className="text-sm font-bold">{confidencePercentage}%</span>
          </div>
          <Progress 
            value={confidencePercentage} 
            className={cn(
              "h-3",
              isReal ? "bg-success/20" : "bg-destructive/20"
            )}
          />
        </div>

        {result.model_type && (
          <div className="flex justify-between items-center text-sm">
            <span className="text-muted-foreground">Model Type:</span>
            <Badge variant="outline" className="capitalize">
              {result.model_type}
            </Badge>
          </div>
        )}

        {result.processing_time && (
          <div className="flex justify-between items-center text-sm">
            <span className="text-muted-foreground">Processing Time:</span>
            <span className="font-medium">{result.processing_time.toFixed(2)}s</span>
          </div>
        )}

        <div className="pt-4 border-t">
          <div className="grid grid-cols-2 gap-4 text-center">
            <div>
              <div className="text-2xl font-bold text-success">
                {isReal ? confidencePercentage : 100 - confidencePercentage}%
              </div>
              <div className="text-xs text-muted-foreground">Authentic</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-destructive">
                {isReal ? 100 - confidencePercentage : confidencePercentage}%
              </div>
              <div className="text-xs text-muted-foreground">Deepfake</div>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};