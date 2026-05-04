"use client";

import { useEffect, useRef, useState } from "react";
import WebcamFeed from "@/components/WebcamFeed";
import TranslationPanel from "@/components/TranslationPanel";
import TextToSignPanel from "@/components/TextToSignPanel";

export default function Home() {
  const [translation, setTranslation] = useState("");
  const [gloss, setGloss] = useState("");
  const [confidence, setConfidence] = useState(0);
  const [isConnected, setIsConnected] = useState(false);
  const ws = useRef<WebSocket | null>(null);

  useEffect(() => {
    // Establish WebSocket Connection
    ws.current = new WebSocket("ws://localhost:8000/ws/predict");
    
    ws.current.onopen = () => setIsConnected(true);
    ws.current.onclose = () => setIsConnected(false);
    
    ws.current.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.translation) {
           setTranslation(data.translation);
           setGloss(data.gloss || "");
           setConfidence(data.confidence);
        } else {
           // Intermittent empty updates when model is uncertain
           setTranslation("");
           setGloss("");
           setConfidence(0);
        }
      } catch (e) {
        console.error(e);
      }
    };

    return () => {
      ws.current?.close();
    };
  }, []);

  const handleFrame = (base64Frame: string) => {
    if (ws.current && ws.current.readyState === WebSocket.OPEN) {
      ws.current.send(base64Frame);
    }
  };

  return (
    <main className="min-h-screen bg-neutral-900 text-white p-6 font-sans">
      <header className="mb-8 flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-blue-400">ASL AI Interpreter</h1>
          <p className="text-gray-400 text-sm mt-1">Real-time Sign Language to English</p>
        </div>
        <div className="flex gap-4">
          <div className="px-3 py-1 rounded-full bg-green-500/20 text-green-400 text-sm">Model: Active</div>
          <div className={`px-3 py-1 rounded-full text-sm ${isConnected ? "bg-blue-500/20 text-blue-400" : "bg-red-500/20 text-red-400"}`}>
             Backend: {isConnected ? "Connected" : "Disconnected"}
          </div>
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Live Webcam View */}
        <div className="lg:col-span-2 flex flex-col gap-6">
          <div className="bg-neutral-800 rounded-xl overflow-hidden border border-neutral-700 shadow-xl flex flex-col">
             <div className="p-4 bg-neutral-800/50 border-b border-neutral-700 flex justify-between items-center">
                 <h2 className="font-semibold text-lg flex items-center gap-2">
                    <span className={`w-2 h-2 rounded-full ${isConnected ? 'bg-red-500 animate-pulse' : 'bg-neutral-500'}`}></span>
                    Live Camera Feed
                 </h2>
             </div>
             <div className="relative aspect-video bg-black flex items-center justify-center">
                 <WebcamFeed onFrame={handleFrame} active={isConnected} />
             </div>
          </div>
          
          <TranslationPanel translation={translation} gloss={gloss} confidence={confidence} />
        </div>

        {/* Right Column: Controls and Text-To-Sign */}
        <div className="flex flex-col gap-6">
          <TextToSignPanel />

          <div className="bg-neutral-800 p-6 rounded-xl border border-neutral-700 shadow-lg">
             <h3 className="font-semibold text-lg mb-4 text-blue-300">Settings / Controls</h3>
             <button className="w-full py-3 bg-blue-600 hover:bg-blue-500 transition-colors rounded-lg font-medium mb-3 text-white">
                Toggle Continuous Mode
             </button>
             <button className="w-full py-3 bg-neutral-700 hover:bg-neutral-600 transition-colors rounded-lg font-medium text-white">
                Recalibrate Model
             </button>
          </div>
        </div>
      </div>
    </main>
  );
}
