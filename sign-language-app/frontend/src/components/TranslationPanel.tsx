"use client";

interface TranslationPanelProps {
  translation: string;
  gloss: string;
  confidence: number;
}

export default function TranslationPanel({ translation, gloss, confidence }: TranslationPanelProps) {
  const getConfidenceColor = (val: number) => {
    if (val > 0.8) return "text-green-400";
    if (val > 0.5) return "text-yellow-400";
    return "text-red-400";
  };

  return (
    <div className="bg-neutral-800 p-6 rounded-xl border border-neutral-700 shadow-xl flex flex-col gap-4">
      <div className="flex justify-between items-center mb-2">
        <h3 className="text-xl font-bold flex items-center gap-2">
           <svg className="w-5 h-5 text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
             <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 5h12M9 3v2m1.048 9.5A18.022 18.022 0 016.412 9m6.088 9h7M11 21l5-10 5 10M12.751 5C11.783 10.77 8.07 15.61 3 18.129" />
           </svg>
           Live Translation
        </h3>
        {translation && (
           <span className={`text-sm font-medium px-3 py-1 bg-black/40 rounded-full ${getConfidenceColor(confidence)}`}>
             {(confidence * 100).toFixed(1)}% Confidence
           </span>
        )}
      </div>

      <div className="bg-neutral-900 border border-neutral-700 p-4 rounded-lg min-h-[120px] flex flex-col justify-between">
        <div className="flex justify-start">
           {gloss && (
             <span className="text-[10px] uppercase font-mono bg-blue-500/20 text-blue-300 px-2 py-0.5 rounded border border-blue-500/30">
               Last Gloss: {gloss}
             </span>
           )}
        </div>
        {translation ? (
           <p className="text-3xl font-bold tracking-wide text-white">{translation}</p>
        ) : (
           <p className="text-neutral-500 italic text-lg">Waiting for sign input...</p>
        )}
      </div>

      <div className="flex justify-between mt-2">
         <button 
            className="flex items-center gap-2 bg-blue-600 hover:bg-blue-500 transition-colors px-4 py-2 rounded-lg text-sm font-medium disabled:opacity-50"
            disabled={!translation}
            onClick={() => {
              const utterance = new SpeechSynthesisUtterance(translation);
              window.speechSynthesis.speak(utterance);
            }}
         >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
            </svg>
            Speak Aloud
         </button>
         
         <button className="text-neutral-400 hover:text-white transition-colors text-sm">Clear History</button>
      </div>
    </div>
  );
}
