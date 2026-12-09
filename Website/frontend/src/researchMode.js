export function researchMode(selected, answerPreviewEnabled) {
  if (selected === 'keyword' || selected === 'scenario') return selected;
  return answerPreviewEnabled === true ? 'answer' : 'scenario';
}
