using AstraTTS.Core.Frontend.TextNorm;
using Xunit;

namespace AstraTTS.Tests
{
    public class EnglishTextNormalizerTests
    {
        [Theory]
        [InlineData("", "")]
        [InlineData("Hello world", "Hello world")]
        [InlineData("Mr. Smith and Dr. Jones", "Mister Smith and Doctor Jones")]
        [InlineData("Mrs. Brown, Prof. Lee", "Missus Brown, Professor Lee")]
        [InlineData("e.g. apples, i.e. fruit", "for example apples, that is fruit")]
        [InlineData("Main St. Co. Ltd. office", "Main Street Company Limited office")]
        [InlineData("Dr.?", "Doctor?")]
        [InlineData("Dr.!", "Doctor!")]
        [InlineData("(Dr.)", "(Doctor)")]
        [InlineData("Main St.", "Main Street")]
        public void Normalize_ExpandsAbbreviations(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("$5.20", "five dollars and twenty cents")]
        [InlineData("$1.01", "one dollar and one cent")]
        [InlineData("$0.00", "zero dollars")]
        [InlineData("£1.01", "one pound and one penny")]
        [InlineData("£2.50", "two pounds and fifty pence")]
        [InlineData("€10", "ten euros")]
        [InlineData("$5 million", "five million dollars")]
        [InlineData("£2 billion", "two billion pounds")]
        [InlineData("€3 thousand", "three thousand euros")]
        [InlineData("-$5.20", "minus five dollars and twenty cents")]
        [InlineData("-€10", "minus ten euros")]
        [InlineData("-10€", "minus ten euros")]
        [InlineData("-$5 million", "minus five million dollars")]
        [InlineData("$1,234.56", "one thousand two hundred thirty four dollars and fifty six cents")]
        [InlineData("-$1,234.56", "minus one thousand two hundred thirty four dollars and fifty six cents")]
        public void Normalize_ExpandsCurrencies(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("2024-10-01", "October first, twenty twenty four")]
        [InlineData("10/1/2023", "October first, twenty twenty three")]
        [InlineData("12/25/99", "December twenty fifth, nineteen ninety nine")]
        [InlineData("07/04/05", "July fourth, two thousand and five")]
        [InlineData("1990s", "nineteen nineties")]
        [InlineData("1980s", "nineteen eighties")]
        [InlineData("1900s", "nineteen hundreds")]
        [InlineData("1800s", "eighteen hundreds")]
        [InlineData("2000s", "two thousands")]
        [InlineData("80s", "eighties")]
        [InlineData("20s", "twenties")]
        public void Normalize_ExpandsDatesAndDecades(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("10:30pm", "ten thirty PM")]
        [InlineData("8:05am", "eight oh five AM")]
        [InlineData("0:15am", "twelve fifteen AM")]
        [InlineData("14:00:30", "fourteen and thirty seconds")]
        public void Normalize_ExpandsTimes(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("1km", "one kilometer")]
        [InlineData("5km", "five kilometers")]
        [InlineData("100km/h", "one hundred kilometers per hour")]
        [InlineData("1 ft", "one foot")]
        [InlineData("6 ft", "six feet")]
        [InlineData("-5℃", "minus five degrees celsius")]
        [InlineData("32℉", "thirty two degrees fahrenheit")]
        [InlineData("1/2 ft", "one half feet")]
        [InlineData("5 s", "five seconds")]
        [InlineData("1 s", "one second")]
        [InlineData("1,000 km", "one thousand kilometers")]
        [InlineData("5 mL", "five milliliters")]
        [InlineData("3 mm", "three millimeters")]
        [InlineData("2 MG", "two milligrams")]
        [InlineData("2 GHz", "two gigahertz")]
        [InlineData("10 MHz", "ten megahertz")]
        [InlineData("50 Hz", "fifty hertz")]
        [InlineData("5 KW", "five kilowatts")]
        [InlineData("10-20 ML", "ten to twenty milliliters")]
        [InlineData("iPhone 5s", "iPhone five s")]
        public void Normalize_ExpandsMeasurements(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("1/2", "one half")]
        [InlineData("-1/2", "minus one half")]
        [InlineData("1/4", "one quarter")]
        [InlineData("3/4", "three quarters")]
        [InlineData("-3/4", "minus three quarters")]
        [InlineData("2/3", "two over three")]
        [InlineData("3.14", "three point one four")]
        [InlineData("-3.14", "minus three point one four")]
        [InlineData("1,234.56", "one thousand two hundred thirty four point five six")]
        [InlineData("-1,234.56", "minus one thousand two hundred thirty four point five six")]
        [InlineData("0.05", "zero point zero five")]
        [InlineData("1,000", "one thousand")]
        [InlineData("1,234", "one thousand two hundred thirty four")]
        [InlineData("-1,234", "minus one thousand two hundred thirty four")]
        [InlineData("1,234,567", "one million two hundred thirty four thousand five hundred sixty seven")]
        [InlineData("10x20", "ten by twenty")]
        [InlineData("2x3x4", "two by three by four")]
        [InlineData("3-1", "three to one")]
        public void Normalize_ExpandsFractionsDecimalsDimensionsAndScores(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("555-1234", "five five five one two three four")]
        [InlineData("800-555-0199", "eight zero zero five five five zero one nine nine")]
        [InlineData("+1-800-555-0199", "plus one eight zero zero five five five zero one nine nine")]
        public void Normalize_ExpandsPhoneNumbers(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("Chapter IV", "Chapter four")]
        [InlineData("World War II", "World War two")]
        [InlineData("Louis XIV", "Louis fourteen")]
        [InlineData("GPT4", "GPT four")]
        [InlineData("3D", "three D")]
        public void Normalize_ExpandsRomanNumeralsAndAlphanumeric(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("C#", "C sharp")]
        [InlineData("F#", "F sharp")]
        [InlineData("C++", "C plus plus")]
        [InlineData(".NET", "dot net")]
        [InlineData("user@example.com", "user at example.com")]
        [InlineData("rock & roll", "rock and roll")]
        [InlineData("50%", "fifty percent")]
        [InlineData("café naïve résumé", "cafe naive resume")]
        public void Normalize_ExpandsSymbolsAndStripsAccents(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("0", "zero")]
        [InlineData("-42", "minus forty two")]
        [InlineData("-1984", "minus one thousand nine hundred eighty four")]
        [InlineData("1984", "nineteen eighty four")]
        [InlineData("2005", "two thousand and five")]
        [InlineData("1000000000000000", "one quadrillion")]
        [InlineData("1000000000000000000", "one quintillion")]
        [InlineData("12345678901234567890", "one two three four five six seven eight nine zero one two three four five six seven eight nine zero")]
        [InlineData("-9223372036854775808", "minus nine two two three three seven two zero three six eight five four seven seven five eight zero eight")]
        public void NormalizeNumbers_ConvertsFallbackIntegersAndYears(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.NormalizeNumbers(input).Trim());
        }

        [Theory]
        [InlineData("$10-20", "ten to twenty dollars")]
        [InlineData("$10-$20", "ten to twenty dollars")]
        [InlineData("€5-10", "five to ten euros")]
        [InlineData("10-20€", "ten to twenty euros")]
        [InlineData("$1.50-2.50", "one dollar and fifty cents to two dollars and fifty cents")]
        [InlineData("It costs $10-20.", "It costs ten to twenty dollars.")]
        [InlineData("5-10 kg", "five to ten kilograms")]
        [InlineData("10-20°C", "ten to twenty degrees celsius")]
        [InlineData("10-20℃", "ten to twenty degrees celsius")]
        [InlineData("-5-10°C", "minus five to ten degrees celsius")]
        [InlineData("1-2 km/h", "one to two kilometers per hour")]
        [InlineData("1.5-2.5 kg", "one point five to two point five kilograms")]
        [InlineData("10-20.5", "ten to twenty point five")]
        [InlineData("1.5-2.5", "one point five to two point five")]
        [InlineData("1.5-2", "one point five to two")]
        [InlineData("It is 10-20.5.", "It is ten to twenty point five.")]
        [InlineData("-5-10", "minus five - ten")]
        [InlineData("1-2-3", "one - two - three")]
        [InlineData("3-1", "three to one")]
        [InlineData("The score is 3-1.", "The score is three to one.")]
        public void Normalize_ExpandsRangesAndGuardsScores(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Fact]
        public void NormalizeSymbols_ConvertsProgrammingAndCommonSymbols()
        {
            string result = EnglishTextNormalizer.NormalizeSymbols("C# & C++ on .NET at 100%");
            Assert.Contains("C sharp", result);
            Assert.Contains("C plus plus", result);
            Assert.Contains("dot net", result);
            Assert.Contains(" and ", result);
            Assert.Contains(" percent ", result);
        }

        [Theory]
        [InlineData("v2.5", "v two point five")]
        [InlineData("GPT3.5", "GPT three point five")]
        [InlineData("1.2.3", "one point two point three")]
        [InlineData("v1.2.3", "v one point two point three")]
        [InlineData("v1.2.3.", "v one point two point three.")]
        [InlineData("1.2.3.", "one point two point three.")]
        [InlineData("1.10.2", "one point ten point two")]
        [InlineData("1.02.3", "one point zero two point three")]
        [InlineData("v2.5a", "v two point five a")]
        [InlineData("Upgrade from v1.2.3 to GPT3.5 at 9am.", "Upgrade from v one point two point three to GPT three point five at nine AM.")]
        [InlineData("example.com", "example.com")]
        [InlineData("Visit example.com for details.", "Visit example.com for details.")]
        public void Normalize_ExpandsVersionNumbersAndPreservesTrailingPeriodsAndDomains(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }

        [Theory]
        [InlineData("H2O", "H two O")]
        [InlineData("G2P", "G two P")]
        [InlineData("B2B", "B two B")]
        [InlineData("GPT4o", "GPT four o")]
        [InlineData("MP3s", "MP three s")]
        [InlineData("A1B2C3", "A one B two C three")]
        public void Normalize_ExpandsMultiPartAlphanumericTokens(string input, string expected)
        {
            string actual = EnglishTextNormalizer.Normalize(input);
            Assert.Equal(expected, actual);
            Assert.DoesNotContain(actual, char.IsAsciiDigit);
        }

        [Theory]
        [InlineData("9am", "nine AM")]
        [InlineData("10pm", "ten PM")]
        [InlineData("9 am", "nine AM")]
        [InlineData("10 pm", "ten PM")]
        [InlineData("12am", "twelve AM")]
        [InlineData("12 pm", "twelve PM")]
        [InlineData("9a.m.", "nine AM")]
        [InlineData("10 p.m.", "ten PM")]
        [InlineData("9am.", "nine AM.")]
        [InlineData("10:30pm.", "ten thirty PM.")]
        [InlineData("I am", "I am")]
        [InlineData("I am ready", "I am ready")]
        [InlineData("I am meeting at 9 am and leaving at 10pm.", "I am meeting at nine AM and leaving at ten PM.")]
        [InlineData("$5 am", "five dollars am")]
        [InlineData("2024 am", "twenty twenty four am")]
        public void Normalize_ExpandsCompactAndSpacedHourOnlyTimesAndPreservesVerbAm(string input, string expected)
        {
            Assert.Equal(expected, EnglishTextNormalizer.Normalize(input));
        }
    }
}
