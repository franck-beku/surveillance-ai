/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        gray: {
          950: '#0a0a0f',
          925: '#0f0f17',
          900: '#13131e',
          850: '#1a1a28',
          800: '#1e1e2e',
          750: '#252538',
          700: '#2d2d45',
        },
        alert: {
          fall:      '#ef4444',
          fight:     '#f97316',
          loiter:    '#eab308',
          abandoned: '#3b82f6',
          intrusion: '#a855f7',
          child:     '#ec4899',
          panic:     '#ef4444',
          follow:    '#f97316',
          normal:    '#22c55e',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      animation: {
        'pulse-fast': 'pulse 0.8s cubic-bezier(0.4,0,0.6,1) infinite',
        'fade-in':    'fadeIn 0.2s ease-out',
        'slide-in':   'slideIn 0.25s ease-out',
      },
      keyframes: {
        fadeIn:  { from: { opacity: '0' },                    to: { opacity: '1' } },
        slideIn: { from: { opacity: '0', transform: 'translateY(-8px)' }, to: { opacity: '1', transform: 'translateY(0)' } },
      },
    },
  },
  plugins: [],
}