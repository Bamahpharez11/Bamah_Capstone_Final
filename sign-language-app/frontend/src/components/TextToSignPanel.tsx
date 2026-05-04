"use client";

import { useState, useRef } from "react";

export default function TextToSignPanel() {
  const [text, setText] = useState("");
  const [isPlaying, setIsPlaying] = useState(false);
  const [clipSequence, setClipSequence] = useState<string[]>([]);
  const [currentClipIdx, setCurrentClipIdx] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");

  const videoRef = useRef<HTMLVideoElement>(null);

  const fetchClips = async () => {
    if (!text) return;
    setIsPlaying(true);
    setErrorMsg("");
    setClipSequence([]);
    setCurrentClipIdx(0);

    try {
      const res = await fetch("http://localhost:8000/text-to-sign", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      if (data.clips && data.clips.length > 0) {
        // Build absolute URLs assuming backend is on 8000
        const fullUrls = data.clips.map((c: string) => `http://localhost:8000${c}`);
        setClipSequence(fullUrls);
      } else {
        setErrorMsg("Could not generate a sequence for this input.");
        setIsPlaying(false);
      }
    } catch (e) {
      console.error(e);
      setErrorMsg("Failed to connect to backend translation engine.");
      setIsPlaying(false);
    }
  };

  const handleVideoEnded = () => {
    if (currentClipIdx < clipSequence.length - 1) {
      setCurrentClipIdx((prev) => prev + 1);
    } else {
      // Sequence finished
      setIsPlaying(false);
      setClipSequence([]);
      setCurrentClipIdx(0);
    }
  };

  return (
    <div className="bg-neutral-800 p-6 rounded-xl border border-neutral-700 shadow-xl flex flex-col gap-4">
       <h3 className="text-xl font-bold flex items-center gap-2">
         Text to Sign
       </h3>
       
       <p className="text-sm text-neutral-400">
         Type an English sentence to see it rendered in American Sign Language.
       </p>

       <textarea 
         rows={3}
         value={text}
         onChange={(e) => setText(e.target.value)}
         placeholder="Type something here (e.g. HELLO FRIEND)..."
         className="w-full bg-neutral-900 text-white border border-neutral-700 rounded-lg p-3 focus:outline-none focus:border-blue-500 resize-none"
       ></textarea>

       {errorMsg && <p className="text-red-400 text-xs">{errorMsg}</p>}

       <button 
         onClick={fetchClips}
         disabled={!text || isPlaying}
         className="w-full py-3 bg-emerald-600 hover:bg-emerald-500 transition-colors rounded-lg font-medium text-white disabled:opacity-50 flex items-center justify-center gap-2"
       >
         {isPlaying ? (
           <>
             <svg className="animate-spin -ml-1 mr-2 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
               <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
               <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
             </svg>
             Rendering Sign...
           </>
         ) : (
           "Play ASL Translation"
         )}
       </button>
       
       <div className="mt-2 relative aspect-video bg-black border border-neutral-700 rounded-lg overflow-hidden flex items-center justify-center">
         {clipSequence.length > 0 ? (
           <video 
             ref={videoRef}
             src={clipSequence[currentClipIdx]}
             autoPlay
             muted
             onEnded={handleVideoEnded}
             className="w-full h-full object-cover"
           />
         ) : (
           <p className="text-neutral-600 text-sm">Avatar/Video playback area</p>
         )}
       </div>
    </div>
  );
}
