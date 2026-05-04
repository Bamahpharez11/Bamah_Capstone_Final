const slider = document.getElementById('slider');
const slides = document.querySelectorAll('.slide');
const prevBtn = document.getElementById('prevBtn');
const nextBtn = document.getElementById('nextBtn');
const progressBar = document.getElementById('progressBar');
const currentSlideText = document.getElementById('currentSlide');

let currentIdx = 0;
const totalSlides = slides.length;

function updatePresentation() {
    // Move Slider
    slider.style.transform = `translateX(-${currentIdx * 100}vw)`;
    
    // Update Counter
    currentSlideText.innerText = currentIdx + 1;
    
    // Update Progress
    const progress = ((currentIdx + 1) / totalSlides) * 100;
    progressBar.style.width = `${progress}%`;
    
    // Update Active Class for Animations
    slides.forEach((s, idx) => {
        if (idx === currentIdx) {
            s.classList.add('active');
        } else {
            s.classList.remove('active');
        }
    });

    // Button states
    prevBtn.style.opacity = currentIdx === 0 ? '0.3' : '1';
    nextBtn.style.opacity = currentIdx === totalSlides - 1 ? '0.3' : '1';
}

nextBtn.addEventListener('click', () => {
    if (currentIdx < totalSlides - 1) {
        currentIdx++;
        updatePresentation();
    }
});

prevBtn.addEventListener('click', () => {
    if (currentIdx > 0) {
        currentIdx--;
        updatePresentation();
    }
});

// Key controls
document.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === ' ') {
        if (currentIdx < totalSlides - 1) {
            currentIdx++;
            updatePresentation();
        }
    } else if (e.key === 'ArrowLeft') {
        if (currentIdx > 0) {
            currentIdx--;
            updatePresentation();
        }
    }
});

// Initialize
updatePresentation();
