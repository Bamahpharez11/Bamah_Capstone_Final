"use client";
import { useEffect, useRef } from "react";

interface WebcamFeedProps {
  onFrame: (base64Data: string) => void;
  active: boolean;
}

export default function WebcamFeed({ onFrame, active }: WebcamFeedProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    async function setupCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch (err) {
        console.error("Error accessing webcam:", err);
      }
    }
    setupCamera();
  }, []);

  // Frame Capture Loop
  useEffect(() => {
    if (!active) return;

    const interval = setInterval(() => {
       if (videoRef.current && canvasRef.current) {
           const ctx = canvasRef.current.getContext("2d");
           if (ctx) {
               ctx.drawImage(videoRef.current, 0, 0, canvasRef.current.width, canvasRef.current.height);
               // Compress highly to avoid overwhelming websocket
               const base64 = canvasRef.current.toDataURL("image/jpeg", 0.5);
               onFrame(base64);
           }
       }
    }, 150); // ~6.6 FPS (enough for coarse MVP hand gesture processing)

    return () => clearInterval(interval);
  }, [active, onFrame]);

  return (
    <div className="w-full h-full relative">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="w-full h-full object-cover transform -scale-x-100"
      />
      <canvas 
        ref={canvasRef} 
        width={640} 
        height={480} 
        className="hidden" 
      />
      {/* Overlay to emulate tracking */}
      <div className="absolute inset-0 border-2 border-emerald-500/30 m-8 rounded-lg pointer-events-none">
         <div className="absolute top-2 left-2 text-emerald-400 text-xs bg-black/50 px-2 py-1 rounded">Hands Tracked</div>
      </div>
    </div>
  );
}
